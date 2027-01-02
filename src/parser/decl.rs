//===- decl.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Parser for Vx declarations, including functions, structs, impl blocks, and foreign modules.
//
//===----------------------------------------------------------------------===//

use super::formatting::{ClauseKind, RecordedKind};
use super::*;
use crate::gid::Visibility;

/// Turn the trailing expression of a function body, written without `;`, into `return <expr>`.
/// A trait default method needs this as much as a normal function does.
fn return_the_trailing_expression(body: &mut [Statement]) {
    let Some(last) = body.last_mut() else {
        return;
    };
    let Statement::ExprStmt(ExprStmtStmt {
        expr,
        has_semi,
        span,
    }) = last
    else {
        return;
    };
    // Two reasons a trailing expression is not the block's value: it produces nothing
    // (an else-less `if`, an `unsafe` block with no trailing expression), or every path
    // through it already returned.
    if *has_semi
        || crate::syntax::expr::yields_no_value(expr)
        || crate::syntax::expr::diverges_on_every_path(expr)
    {
        return;
    }
    *last = Statement::Return(ReturnStmt {
        expr: Some(expr.clone()),
        span: *span,
    });
}

impl<'a> Parser<'a> {
    /// The message for a `#` where an item should start. Vx has no attributes. For
    /// `#[derive(Clone)]` and `#[derive(Copy)]`, it shows the `impl` to write instead.
    fn attribute_message(&self) -> String {
        let mut message = String::from("Vx has no attributes yet, so `#[...]` does not work.");
        let is_derive = self.peek_n(1).kind == TokenType::LeftBracket
            && self.peek_n(2).kind == TokenType::Identifier("derive")
            && self.peek_n(3).kind == TokenType::LeftParen;
        if !is_derive {
            return message;
        }
        let mut impls = Vec::new();
        let mut offset = 4;
        while let TokenType::Identifier(name) = self.peek_n(offset).kind {
            match name {
                "Clone" => {
                    impls.push("`impl Clone for Type { fn clone(self : &Self) -> Self { ... } }`")
                }
                "Copy" => impls.push("`impl Copy for Type {}`"),
                _ => {}
            }
            offset += 1;
            if self.peek_n(offset).kind != TokenType::Comma {
                break;
            }
            offset += 1;
        }
        if !impls.is_empty() {
            message.push_str(&format!(
                " Write the impl yourself: {}.",
                impls.join(" and ")
            ));
        }
        message
    }

    pub(crate) fn expect_identifier(&mut self, msg: &str) -> ParseResult<'a, String> {
        let token = self.advance();
        match &token.kind {
            TokenType::Identifier(s) => Ok(s.to_string()),
            // Keywords (including `transfer`) cannot bind a name. Capital `Transfer` for
            // `impl Transfer<...>` is an Identifier, so it still parses; the `transfer(...)`
            // call form is handled in the expression parser, not here.
            other if other.is_keyword() => Err(self.error_at(
                token,
                &format!("`{}` is a keyword and cannot be used as a name", other),
            )),
            _ => Err(self.error_at(token, msg)),
        }
    }

    /// The parameters of a function. With `extent_names`, a tensor type of a parameter can name
    /// its run-time extents, as `?n` does in `t : &Tensor<f32, [?n]>`.
    fn parse_comma_separated_params(
        &mut self,
        extent_names: bool,
    ) -> ParseResult<'a, Vec<(crate::symbol::Symbol, Type)>> {
        let mut params: Vec<(crate::symbol::Symbol, crate::syntax::types::Type)> = Vec::new();
        let mut name_tokens = Vec::new();
        if !self.check(&TokenType::RightParen) {
            loop {
                let start = self.pos;
                let is_mut = self.match_token(&TokenType::Mut);
                // Keep the name token so a missing type on `self` can point at the name.
                let name_token = self.peek().clone();
                let at = self.pos;
                let name = self.expect_identifier("Expected parameter name")?;
                // A parameter of a function with a body is in scope in the body, one level of
                // braces down.
                if extent_names {
                    self.note_local(&name, at, 1);
                }
                if is_mut {
                    self.mut_params.push(name.clone().into());
                }
                // Rust lets a method take a bare `self`. Vx needs an explicit type. Say so
                // instead of "Expected ':'". Suggest `Self`, which works in an impl and in a trait.
                if name == "self" && !self.check(&TokenType::Colon) {
                    return Err(self.error_at(
                        &name_token,
                        "`self` needs a type. Write `self : &Self`, `self : &mut Self` or `self : Self`.",
                    ));
                }
                self.consume(&TokenType::Colon, "Expected ':'")?;
                let type_start = self.pos;
                let outer = std::mem::replace(&mut self.extent_names_allowed, extent_names);
                let ty = self.parse_type();
                self.extent_names_allowed = outer;
                let ty = ty?;
                let mut anywhere = Vec::new();
                ty.all_extent_names(&mut anywhere);
                let at_top =
                    crate::syntax::types::extent_names(&[(name.clone().into(), ty.clone())]);
                if anywhere.len() != at_top.len() {
                    return Err(self.error_at(
                        &name_token,
                        &format!(
                            "parameter `{name}`: a name such as `?{}` can stand only in the \
                             tensor type of the parameter itself, as in `t : &Tensor<f32, [?n]>`",
                            anywhere[0]
                        ),
                    ));
                }
                self.record(RecordedKind::ParameterType, type_start);
                self.record(RecordedKind::Parameter, start);
                params.push((name.into(), ty));
                name_tokens.push(name_token);

                if !self.match_token(&TokenType::Comma) {
                    break;
                }
            }
        }
        // An extent name is a variable of the body, as a parameter is.
        for (extent, _, _) in crate::syntax::types::extent_names(&params) {
            if let Some(i) = params.iter().position(|(p, _)| *p == extent) {
                return Err(self.error_at(
                    &name_tokens[i],
                    &format!(
                        "`?{extent}` names an extent, so no parameter can have the name `{extent}`"
                    ),
                ));
            }
        }
        Ok(params)
    }

    pub(crate) fn parse_generic_params(&mut self) -> ParseResult<'a, Vec<GenericParam>> {
        let mut generics = Vec::new();
        let start = self.pos;
        if self.match_token(&TokenType::LeftAngle) {
            while !self.check(&TokenType::RightAngle) && !self.check(&TokenType::Eof) {
                if self.check(&TokenType::Identifier("const")) {
                    self.advance(); // consume const
                    let name = self.expect_identifier("Expected const parameter name")?;
                    self.consume(&TokenType::Colon, "Expected ':' after const parameter name")?;
                    let ty = self.parse_type()?;
                    self.generic_params.push(name.clone());
                    generics.push(GenericParam::Const {
                        name: name.into(),
                        ty,
                    });
                } else {
                    let name = self.expect_identifier("Expected generic parameter name")?;
                    self.generic_params.push(name.clone());
                    let mut bounds = Vec::new();
                    if self.match_token(&TokenType::Colon) {
                        loop {
                            bounds.push(self.parse_trait_bound()?);
                            if !self.match_token(&TokenType::Plus) {
                                break;
                            }
                        }
                    }
                    generics.push(GenericParam::Type {
                        name: name.into(),
                        bounds,
                    });
                }
                if !self.match_token(&TokenType::Comma) {
                    break;
                }
            }
            self.consume(
                &TokenType::RightAngle,
                "Expected '>' after generic parameters",
            )?;
            self.record(RecordedKind::GenericParameters, start);
        }
        Ok(generics)
    }

    /// One bound after a type parameter's `:`: a trait name, then optionally its type arguments
    /// and associated-type bindings in angle brackets, as in `Sum<i64>` or `Iterator<Item = T>`.
    /// A `Name =` inside the brackets starts a binding; anything else is a type argument.
    fn parse_trait_bound(&mut self) -> ParseResult<'a, crate::syntax::TraitBound> {
        let trait_name = match self.advance().kind.clone() {
            TokenType::Identifier(s) => s.to_string(),
            // `<D: Topology>` -- `Topology` is a keyword, not an identifier.
            TokenType::Topology => "Topology".to_string(),
            // `<M: Memory>` -- so is `Memory`.
            TokenType::Memory => "Memory".to_string(),
            _ => return Err(self.error("Expected trait bound identifier")),
        };
        let mut bound = crate::syntax::TraitBound::named(&trait_name);
        if self.match_token(&TokenType::LeftAngle) {
            while !self.check(&TokenType::RightAngle) && !self.check(&TokenType::Eof) {
                let binding_name = match &self.peek().kind {
                    TokenType::Identifier(s)
                        if matches!(self.peek_n(1).kind, TokenType::Equals) =>
                    {
                        Some(s.to_string())
                    }
                    _ => None,
                };
                match binding_name {
                    Some(name) => {
                        self.advance();
                        self.advance();
                        bound.bindings.push((name.into(), self.parse_type()?));
                    }
                    None => bound.args.push(self.parse_type()?),
                }
                if !self.match_token(&TokenType::Comma) {
                    break;
                }
            }
            self.consume(
                &TokenType::RightAngle,
                "Expected '>' after the trait bound's arguments",
            )?;
        }
        Ok(bound)
    }

    /// `extern fn`: a function with a body that the object file exports to C.
    pub(crate) fn at_extern_fn(&self) -> bool {
        self.check(&TokenType::Extern) && matches!(self.peek_n(1).kind, TokenType::Fn)
    }

    /// `pub`, `pkg` or neither, before an item. `pkg` and `ws` are levels only before `fn`,
    /// `unsafe`, `extern`, `safe`, `struct`, `enum`, `trait` or `const`. So a call of a macro
    /// with either name can still start an item, and a variable in a function body can have
    /// either name.
    pub(crate) fn parse_visibility(&mut self) -> ParseResult<'a, Visibility> {
        if self.match_token(&TokenType::Pub) {
            if self.check(&TokenType::LeftParen) {
                return Err(self.error(
                    "Vx has no `pub(..)`. Write `pkg fn` for a function that each file of its \
                     package can call",
                ));
            }
            return Ok(Visibility::Public);
        }
        if self.at_level_word("pkg") {
            self.advance();
            return Ok(Visibility::Package);
        }
        if self.at_level_word("ws") {
            return Err(self.error(
                "`ws` needs a workspace group, and Vx has no manifest to declare one yet. Write \
                 `pkg` or `pub`",
            ));
        }
        Ok(Visibility::Private)
    }

    /// Whether `pub {`, `pkg {` or `ws {` starts a block here. Each item in the block gets the
    /// level of the block.
    pub(crate) fn at_level_block(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenType::Pub | TokenType::Identifier("pkg") | TokenType::Identifier("ws")
        ) && self.peek_n(1).kind == TokenType::LeftBrace
    }

    /// Read `pub {` or `pkg {`, and give the level of the block. `open` is the block that the
    /// parser is already in.
    pub(crate) fn parse_level_block_start(
        &mut self,
        open: Option<Visibility>,
        has_doc_comment: bool,
    ) -> ParseResult<'a, Visibility> {
        let level = match self.peek().kind {
            TokenType::Pub => Visibility::Public,
            TokenType::Identifier("pkg") => Visibility::Package,
            _ => {
                return Err(self.error(
                    "`ws` needs a workspace group, and Vx has no manifest to declare one yet. \
                     Write `pkg` or `pub`",
                ))
            }
        };
        if let Some(outer) = open {
            return Err(self.error(&format!(
                "a `{} {{ }}` block cannot be in a `{} {{ }}` block",
                level_word(level),
                level_word(outer)
            )));
        }
        if has_doc_comment {
            return Err(
                self.error("a doc comment cannot be on a block. Write it on an item in the block")
            );
        }
        self.advance();
        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
        Ok(level)
    }

    /// The level of an item: `written`, or the level of the block `open` that holds the item.
    /// An item in a block cannot write a level of its own.
    pub(crate) fn level_in_block(
        &self,
        written: Visibility,
        open: Option<Visibility>,
        at: &Token<'a>,
    ) -> ParseResult<'a, Visibility> {
        match open {
            None => Ok(written),
            Some(level) if written == Visibility::Private => Ok(level),
            Some(level) => Err(self.error_at(
                at,
                &format!(
                    "an item in a `{} {{ }}` block gets the level of the block. Remove `{}`, or \
                     move the item out of the block",
                    level_word(level),
                    level_word(written)
                ),
            )),
        }
    }

    /// Whether the level `word`, such as `pkg`, starts an item here.
    pub(crate) fn at_level_word(&self, word: &str) -> bool {
        self.peek().kind == TokenType::Identifier(word)
            && (matches!(
                self.peek_n(1).kind,
                TokenType::Fn | TokenType::Unsafe | TokenType::Extern | TokenType::Safe
            ) || self.at_type_item(1)
                || self.at_impl_item(1))
    }

    /// Whether an impl starts `n` tokens ahead: `impl`, `unsafe impl`, `extern impl` or
    /// `unsafe extern impl`.
    fn at_impl_item(&self, n: usize) -> bool {
        let mut k = n;
        while k < n + 2 && matches!(self.peek_n(k).kind, TokenType::Unsafe | TokenType::Extern) {
            k += 1;
        }
        self.peek_n(k).kind == TokenType::Impl
    }

    /// Whether `pub`, `pkg` or `ws` starts an impl here.
    fn at_impl_level(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenType::Pub | TokenType::Identifier("pkg") | TokenType::Identifier("ws")
        ) && self.at_impl_item(1)
    }

    /// Read the level before an impl.
    fn parse_impl_level(&mut self) -> ParseResult<'a, (Token<'a>, Visibility)> {
        let at = self.peek().clone();
        if self.at_level_word("ws") {
            return Err(self.error(
                "`ws` needs a workspace group, and Vx has no manifest to declare one yet. Write \
                 `pkg impl`, or write no level",
            ));
        }
        Ok((at, self.parse_visibility()?))
    }

    /// Give `ib` the level that the program wrote before it. Only a trait impl takes a level,
    /// and only `pkg`.
    fn set_impl_level(
        &self,
        ib: &mut ImplBlock,
        level: Option<&(Token<'a>, Visibility)>,
    ) -> ParseResult<'a, ()> {
        let Some((at, level)) = level else {
            return Ok(());
        };
        // The traits that the compiler uses by itself. A `for` loop calls `Iterator::next` with
        // no check (rule 4 of docs/lang/visibility.md).
        const USED_BY_THE_COMPILER: [&str; 10] = [
            "Copy",
            "Drop",
            "Iterator",
            "IntoIterator",
            "Send",
            "Sync",
            "Relocatable",
            "HostOnly",
            "SenderOfAChannel",
            "ReceiverOfAChannel",
        ];
        let word = if *level == Visibility::Public {
            "pub"
        } else {
            "pkg"
        };
        match &ib.trait_name {
            None => Err(self.error_at(
                at,
                &format!(
                    "an inherent impl takes no level. Write the level on each of its methods, as \
                     in `{word} fn`"
                ),
            )),
            Some(_) if *level == Visibility::Public => Err(self.error_at(
                at,
                "an impl of a trait has the level of the trait, so it takes no `pub`. Write `pkg \
                 impl` to keep the impl in its package",
            )),
            Some(t) if USED_BY_THE_COMPILER.contains(&t.as_ref()) => Err(self.error_at(
                at,
                &format!(
                    "the compiler uses an impl of `{t}` by itself, in each package that has a \
                     value of the type. So the impl cannot be `pkg`"
                ),
            )),
            Some(_) => {
                ib.visibility = *level;
                Ok(())
            }
        }
    }

    /// Whether a struct, an enum, a trait or a constant starts `n` tokens ahead.
    fn at_type_item(&self, n: usize) -> bool {
        matches!(
            self.peek_n(n).kind,
            TokenType::Struct | TokenType::Enum | TokenType::Trait
        ) || self.at_sealed_trait(n)
            || self.at_const_item_at(n)
    }

    /// Whether `sealed trait` starts `n` tokens ahead. `sealed` is a keyword only before `trait`,
    /// so a variable can still be named `sealed`.
    fn at_sealed_trait(&self, n: usize) -> bool {
        self.peek_n(n).kind == TokenType::Identifier("sealed")
            && self.peek_n(n + 1).kind == TokenType::Trait
    }

    /// Whether `pub`, `pkg` or `ws` starts a struct, an enum, a trait or a constant here.
    fn at_type_item_level(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenType::Pub | TokenType::Identifier("pkg") | TokenType::Identifier("ws")
        ) && self.at_type_item(1)
    }

    /// Whether a function declaration starts here: `fn`, or `unsafe fn`.
    pub(crate) fn at_fn_start(&self) -> bool {
        self.check(&TokenType::Fn)
            || (self.check(&TokenType::Unsafe) && matches!(self.peek_n(1).kind, TokenType::Fn))
    }

    /// One side of a `where Reachable<A, B>` clause: a bare name or a `Topology::X` reference.
    fn parse_reachable_side(&mut self) -> ParseResult<'a, crate::syntax::ReachableSide> {
        let bare = !self.check(&TokenType::Topology);
        let topology = self.parse_topology_operand()?;
        Ok(crate::syntax::ReachableSide { topology, bare })
    }

    /// The type after a function's `->`.
    fn parse_recorded_return_type(&mut self) -> ParseResult<'a, Type> {
        let start = self.pos;
        let return_type = self.parse_return_type()?;
        self.record(RecordedKind::ReturnType, start);
        Ok(return_type)
    }

    /// Each `requires` or `ensures` clause of a function, as `keyword` says. With `block_follows`,
    /// a `{` after a clause starts the body or a default body, not a struct literal.
    fn parse_contract_clauses(
        &mut self,
        keyword: &TokenType<'a>,
        kind: ClauseKind,
        block_follows: bool,
    ) -> ParseResult<'a, Vec<Expr>> {
        let mut conditions = Vec::new();
        loop {
            let start = self.pos;
            if !self.match_token(keyword) {
                return Ok(conditions);
            }
            let condition = if block_follows {
                self.parse_expr_before_block()?
            } else {
                self.parse_expr()?
            };
            conditions.push(condition);
            self.record(RecordedKind::Clause(kind), start);
        }
    }

    pub fn parse_function(&mut self) -> ParseResult<'a, Function> {
        // A top-level `pub fn` has its `pub` read before this, so one here is on a method.
        if self.check(&TokenType::Pub) {
            return Err(self.error("`pub` is not allowed here"));
        }
        if self.check(&TokenType::Unsafe) {
            let level = match &self.peek_n(1).kind {
                TokenType::Pub => Some("pub"),
                TokenType::Identifier("pkg") => Some("pkg"),
                _ => None,
            };
            if let Some(level) = level {
                return Err(self.error(&format!(
                    "write `{level} unsafe fn`: `{level}` comes before `unsafe`"
                )));
            }
        }
        let start = self.pos;
        // The expansion id of `unsafe` or `fn`, so `--no-trusted-code` finds the file that
        // wrote it.
        let first = self.peek().expansion;
        let is_unsafe = self.match_token(&TokenType::Unsafe);
        self.consume(&TokenType::Fn, "Expected 'fn'")?;

        let name_token = self.peek();
        let span = crate::syntax::Span {
            line: name_token.line,
            column: name_token.column,
            length: name_token.length,
            expansion: first,
        };
        let name = self.expect_identifier("Expected function name")?;

        let mut generics = self.parse_generic_params()?;

        let parameters_start = self.pos;
        self.consume(&TokenType::LeftParen, "Expected '(' after function name")?;
        self.mut_params.clear();
        let params = self.parse_comma_separated_params(true)?;
        let mut_params = std::mem::take(&mut self.mut_params);
        self.consume(&TokenType::RightParen, "Expected ')'")?;
        self.record(RecordedKind::ParameterList, parameters_start);
        if name == "main" && takes_a_root_and_more(&params) {
            return Err(self.error_at(
                name_token,
                "A `main` that takes a `Root` can take one more parameter only: the words of \
                 the command line, as a `Vec<String>`",
            ));
        }

        let mut topology = Topology::CPU;
        let clause_start = self.pos;
        if self.match_token(&TokenType::On) {
            topology = self.parse_topology_or_any()?;
            self.record(RecordedKind::Clause(ClauseKind::On), clause_start);
        }
        // `on Topology::Any` is short for `<D : Topology> .. on Topology::D` with a `D` that no
        // parameter names.
        if topology == Topology::Custom(crate::syntax::ANY_TOPOLOGY.into(), None) {
            generics.push(GenericParam::Type {
                name: crate::syntax::ANY_TOPOLOGY_PARAM.into(),
                bounds: vec![crate::syntax::TraitBound::named("Topology")],
            });
            // The end of this function pops one name for each generic.
            self.generic_params
                .push(crate::syntax::ANY_TOPOLOGY_PARAM.to_string());
            topology = Topology::Custom(crate::syntax::ANY_TOPOLOGY_PARAM.into(), None);
        }

        if !self.match_token(&TokenType::Arrow) {
            // In Vx, '->' is currently required for functions in parse_function
            return Err(self.error("Expected '->'"));
        }
        let return_type = self.parse_recorded_return_type()?;

        let requires =
            self.parse_contract_clauses(&TokenType::Requires, ClauseKind::Requires, true)?;
        let ensures =
            self.parse_contract_clauses(&TokenType::Ensures, ClauseKind::Ensures, true)?;

        // `without invariant`: `without` is a name everywhere else.
        let without_invariant = self.check(&TokenType::Identifier("without"))
            && matches!(self.peek_n(1).kind, TokenType::Invariant);
        if without_invariant {
            self.advance();
            self.advance();
        }

        // `where Reachable<A, B> [, Reachable<C, D>]*` -- topology transfer constraints.
        //
        // The name says what the constraint actually tests: a transfer PATH exists from A to
        // B in the cost graph. It does not name any particular lowering, and its arguments are
        // topologies, not memory spaces. It was called `Transfer<A, B>` until Vx#353, which is
        // the name the edge lowering now uses (`impl Transfer<Memory::A, Memory::B> for
        // Topology::X`) with a different kind of argument -- so the two had to part.
        let mut where_transfers: Vec<(crate::syntax::ReachableSide, crate::syntax::ReachableSide)> =
            Vec::new();
        let where_start = self.pos;
        if self.match_token(&TokenType::Where) {
            loop {
                let cname = self
                    .expect_identifier("Expected a `Reachable<A, B>` constraint after 'where'")?;
                if cname != "Reachable" {
                    // `Transfer` gets its own message: it was the old spelling of exactly this
                    // constraint, so a program carrying it is out of date rather than wrong.
                    if cname == "Transfer" {
                        return Err(self.error(
                            "`where Transfer<A, B>` is now `where Reachable<A, B>`; the name \
                             `Transfer` belongs to the edge lowering (`impl Transfer<Memory::A, \
                             Memory::B> for Topology::X`), whose arguments are memory spaces",
                        ));
                    }
                    return Err(self.error(&format!(
                        "Unsupported where-constraint '{}' (only `Reachable<A, B>` is supported)",
                        cname
                    )));
                }
                self.consume(&TokenType::LeftAngle, "Expected '<' after Reachable")?;
                let a = self.parse_reachable_side()?;
                self.consume(&TokenType::Comma, "Expected ',' in Reachable<A, B>")?;
                let b = self.parse_reachable_side()?;
                self.consume(&TokenType::RightAngle, "Expected '>' after Reachable<A, B>")?;
                where_transfers.push((a, b));
                if !self.match_token(&TokenType::Comma) {
                    break;
                }
            }
            self.record(RecordedKind::Clause(ClauseKind::Where), where_start);
        }
        self.record(RecordedKind::FunctionHeader, start);

        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
        let mut body = Vec::new();
        self.parse_function_body(&mut body)?;

        return_the_trailing_expression(&mut body);

        self.consume(&TokenType::RightBrace, "Expected '}'")?;
        self.record(RecordedKind::FunctionDeclaration, start);

        // Remove generic params from scope
        for _ in 0..generics.len() {
            self.generic_params.pop();
        }

        Ok(Function {
            locals: Vec::new(),
            is_unsafe,
            visibility: crate::gid::Visibility::Private,
            exported: false,
            without_invariant,
            name: name.into(),
            generics,
            params,
            mut_params,
            topology,
            return_type,
            requires,
            ensures,
            where_transfers,
            body,
            doc_comment: None,
            span,
            file: None,
            package: None,
        })
    }

    /// Parse a user-defined topology declaration and register its descriptor:
    ///
    /// ```text
    /// Topology <Name> {
    ///     memory: Memory::<Space>            // required: default placement
    ///     visible: [Memory::<Space>, ...]    // optional: extra unified-memory reach
    /// }
    /// ```
    ///
    /// The whole effect is registering the descriptor in the global topology registry
    /// (`crate::arch`), so nothing is stored in the AST. `Topology::<Name>` uses elsewhere
    /// then resolve to `Topology::Custom(<Name>, ..)` and pick up this description.
    pub(crate) fn parse_topology_decl(&mut self) -> ParseResult<'a, crate::arch::TopologyDecl> {
        self.consume(&TokenType::Topology, "Expected 'Topology'")?;
        let place_span = self.next_span();
        let name = match &self.advance().kind {
            TokenType::Identifier(s) => crate::symbol::Symbol::from(*s),
            _ => return Err(self.error("Expected a name after 'Topology'")),
        };
        self.consume(
            &TokenType::LeftBrace,
            "Expected '{' in topology declaration",
        )?;

        let mut default_space: Option<MemorySpace> = None;

        let mut arch: Option<crate::symbol::Symbol> = None;
        let mut visibility: Vec<MemorySpace> = Vec::new();
        let mut visible_given = false;
        let mut transfers: Vec<crate::arch::TransferEdge> = Vec::new();
        let mut dtypes: Option<Vec<crate::syntax::ElementType>> = None;
        let mut chip: Option<crate::symbol::Symbol> = None;
        let mut offload = false;
        let mut levels: Option<Vec<crate::arch::Level>> = None;
        let mut count: Option<u64> = None;
        let mut isa: Option<crate::symbol::Symbol> = None;
        let mut features: Option<Vec<crate::symbol::Symbol>> = None;

        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            // `transfer Memory::<From> -> Memory::<To> : <cost> [relaxed|sync]` -- a declared
            // morphism (an edge added to the cost graph), with an optional consistency grade
            // (default synchronizing). Uses the `transfer` keyword, so no colon.
            if self.check(&TokenType::Transfer) {
                self.advance();
                let from = self.parse_memory_space()?;
                self.consume(&TokenType::Arrow, "Expected '->' in transfer clause")?;
                let to = self.parse_memory_space()?;
                // The cost is optional, and when present may be either a link bandwidth
                // (`: 64 GB/s`) or a unitless relative cost (`: 300`). Omitting it declares
                // reachability and leaves the cost to the endpoints' bandwidths -- which is the
                // normal case for a hop between nested spaces, and the only way to avoid declaring
                // a second cost for an edge that already has a derivable one (E6013).
                let cost = if self.match_token(&TokenType::Colon) {
                    self.parse_edge_cost()?
                } else {
                    crate::arch::EdgeCost::Derived
                };
                // Optional trailing markers, in any order: a `relaxed` / `sync` consistency
                // grade (default synchronizing), and `copy_engine` -- the declaration that a
                // hardware engine (a DMA, Ampere's cp.async) can drive this hop. `copy_engine`
                // is what makes `raw::async_copy` legal in a lowering for this edge (Vx#353).
                let mut sync = true;
                let mut copy_engine = false;
                while let TokenType::Identifier(s) = &self.peek().kind {
                    match *s {
                        "relaxed" => {
                            self.advance();
                            sync = false;
                        }
                        "sync" => {
                            self.advance();
                            sync = true;
                        }
                        "copy_engine" => {
                            self.advance();
                            copy_engine = true;
                        }
                        _ => break,
                    }
                }
                transfers.push(crate::arch::TransferEdge {
                    from,
                    to,
                    cost,
                    sync,
                    copy_engine,
                });
                self.match_token(&TokenType::Comma);
                continue;
            }

            let field = match &self.advance().kind {
                TokenType::Identifier(s) => s.to_string(),
                other => {
                    return Err(
                        self.error(&format!("Expected a topology field name, got {:?}", other))
                    )
                }
            };
            self.consume(&TokenType::Colon, "Expected ':' after topology field")?;
            match field.as_str() {
                // The instruction set this topology executes. A machine description that
                // does not say this cannot answer what code to emit for it, and nothing
                // else in the file implies it -- a filename and a comment are not readable
                // by the compiler.
                "arch" => {
                    arch = Some(match &self.advance().kind {
                        TokenType::Identifier(s) => crate::symbol::Symbol::from(&**s),
                        other => {
                            return Err(self.error(&format!(
                                "`arch:` expects an identifier (x86_64, aarch64, nvptx64, amdgcn), got {:?}",
                                other
                            )))
                        }
                    });
                }
                "memory" => default_space = Some(self.parse_memory_space()?),
                "visible" => {
                    visible_given = true;
                    self.consume(&TokenType::LeftBracket, "Expected '[' after 'visible'")?;
                    while !self.check(&TokenType::RightBracket) && !self.check(&TokenType::Eof) {
                        visibility.push(self.parse_memory_space()?);
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                    self.consume(&TokenType::RightBracket, "Expected ']' after visible list")?;
                }
                // Which element types this hardware can represent. Absent is undeclared and
                // undeclared is permissive -- an empty list would say the machine can hold no
                // data at all, which is never what a machine file means to say, so it is
                // refused here rather than silently rejecting every program placed on it.
                "dtypes" => {
                    self.consume(&TokenType::LeftBracket, "Expected '[' after 'dtypes'")?;
                    let mut listed: Vec<crate::syntax::ElementType> = Vec::new();
                    while !self.check(&TokenType::RightBracket) && !self.check(&TokenType::Eof) {
                        let name = match &self.advance().kind {
                            TokenType::Identifier(s) => s.to_string(),
                            other => {
                                return Err(self.error(&format!(
                                    "`dtypes:` expects element type names, got {:?}",
                                    other
                                )))
                            }
                        };
                        match name.parse::<crate::syntax::ElementType>() {
                            Ok(e) => listed.push(e),
                            Err(_) => {
                                return Err(self.error(&format!(
                                    "`dtypes:` does not know the element type '{}'",
                                    name
                                )))
                            }
                        }
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                    self.consume(&TokenType::RightBracket, "Expected ']' after dtypes list")?;
                    if listed.is_empty() {
                        return Err(self.error(
                            "`dtypes:` is empty, which would say this machine can represent no \
                             element type at all; omit the field to leave it unstated",
                        ));
                    }
                    dtypes = Some(listed);
                }
                "chip" => {
                    chip = Some(match &self.advance().kind {
                        TokenType::Identifier(s) if s.starts_with("sm_") => {
                            crate::symbol::Symbol::from(&**s)
                        }
                        other => {
                            return Err(self.error(&format!(
                                "`chip:` expects a GPU generation such as sm_90a, got {:?}",
                                other
                            )))
                        }
                    });
                }
                "levels" => levels = Some(self.parse_levels()?),
                // How many devices of this kind the machine has. `Topology::<Name>[i]` names one.
                // The compiler gives each device its own dispatch id and checks each for a
                // collision, so the count has a limit.
                "count" => {
                    let n = self.parse_level_count("count")?;
                    if n > crate::arch::MAX_TOPOLOGY_COUNT {
                        return Err(self.error(&format!(
                            "`count:` is at most {}, got {n}",
                            crate::arch::MAX_TOPOLOGY_COUNT
                        )));
                    }
                    count = Some(n);
                }
                "offload" => {
                    offload = match &self.advance().kind {
                        TokenType::Identifier(s) if &**s == "true" => true,
                        TokenType::Identifier(s) if &**s == "false" => false,
                        other => {
                            return Err(self.error(&format!(
                                "`offload:` expects true or false, got {:?}",
                                other
                            )))
                        }
                    };
                }
                "isa" => {
                    let mut name = match &self.advance().kind {
                        TokenType::Identifier(s) => String::from(&**s),
                        other => {
                            return Err(self.error(&format!(
                                "`isa:` expects a CPU name such as sifive-u74, got {:?}",
                                other
                            )))
                        }
                    };
                    // A part after a `-` can be a number, as in `x86-64-v3`.
                    while self.match_token(&TokenType::Minus) {
                        match &self.advance().kind {
                            TokenType::Identifier(s) | TokenType::Number(s) => {
                                name.push('-');
                                name.push_str(s);
                            }
                            other => {
                                return Err(self.error(&format!(
                                    "`isa:` expects a name or a number after '-', got {:?}",
                                    other
                                )))
                            }
                        }
                    }
                    isa = Some(crate::symbol::Symbol::from(name.as_str()));
                }

                "features" => {
                    self.consume(&TokenType::LeftBracket, "Expected '[' after 'features'")?;
                    let mut listed: Vec<crate::symbol::Symbol> = Vec::new();
                    while !self.check(&TokenType::RightBracket) && !self.check(&TokenType::Eof) {
                        listed.push(match &self.advance().kind {
                            TokenType::Identifier(s) => crate::symbol::Symbol::from(&**s),
                            other => {
                                return Err(self.error(&format!(
                                "`features:` expects extension names such as v or zfh, got {:?}",
                                other
                            )))
                            }
                        });
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                    self.consume(&TokenType::RightBracket, "Expected ']' after features list")?;
                    if listed.is_empty() {
                        return Err(self.error(
                            "`features:` is empty, which says nothing; omit the field to leave it unstated",
                        ));
                    }
                    features = Some(listed);
                }

                other => return Err(self.error(&format!("Unknown topology field '{}'", other))),
            }
            self.match_token(&TokenType::Comma);
        }
        self.consume(
            &TokenType::RightBrace,
            "Expected '}' to close topology declaration",
        )?;

        let default_space = match default_space {
            Some(s) => s,
            None => return Err(self.error("topology declaration needs a `memory:` field")),
        };
        if chip.is_some() && arch.as_ref().map(|a| a.as_ref()) != Some("nvptx64") {
            return Err(self.error("`chip:` names an NVIDIA GPU, so it needs `arch: nvptx64`"));
        }
        if let Some(levels) = &levels {
            self.check_levels_for_arch(levels, arch.as_ref().map(|a| a.as_ref()))?;
        }
        // With no explicit `visible`, a topology sees exactly its own default space. An
        // explicit `visible` list is respected verbatim, so an inconsistent one (default
        // not listed) is caught by the coherence check (E6005) rather than silently fixed.
        if !visible_given {
            visibility.push(default_space.clone());
        }

        // Carry the descriptor on the AST (no global registration): the caller pushes it onto
        // `Program.topologies`, and sema seeds the per-compilation cost graph from there.
        Ok(crate::arch::TopologyDecl {
            place: crate::syntax::DeclPlace {
                file: None,
                span: place_span,
            },
            name,
            descriptor: crate::arch::TopologyDescriptor {
                arch,
                default_space,
                visibility,
                transfers,
                dtypes,
                chip,
                levels,
                offload,
                count,
                isa,
                features,
            },
        })
    }

    /// `levels: [blocks(max_lanes: 1024, memory: cta), subgroups(lanes: 32), lanes(..)]`. The
    /// place of an entry gives its kind: the first is a block, the last a lane, and a middle one
    /// a subgroup.
    fn parse_levels(&mut self) -> ParseResult<'a, Vec<crate::arch::Level>> {
        use crate::arch::LevelKind;
        self.consume(&TokenType::LeftBracket, "Expected '[' after 'levels'")?;
        let mut entries = Vec::new();
        while !self.check(&TokenType::RightBracket) && !self.check(&TokenType::Eof) {
            let name = match &self.advance().kind {
                TokenType::Identifier(s) => crate::symbol::Symbol::from(*s),
                other => {
                    return Err(self.error(&format!(
                        "`levels:` expects a level name such as `blocks`, got {:?}",
                        other
                    )))
                }
            };
            let (mut max_lanes, mut lanes, mut memory) = (None, None, None);
            if self.match_token(&TokenType::LeftParen) {
                while !self.check(&TokenType::RightParen) && !self.check(&TokenType::Eof) {
                    let fact = match &self.advance().kind {
                        TokenType::Identifier(s) => s.to_string(),
                        other => {
                            return Err(self.error(&format!(
                                "Expected `max_lanes`, `lanes` or `memory` in a level, got {:?}",
                                other
                            )))
                        }
                    };
                    self.consume(&TokenType::Colon, "Expected ':' after a fact of a level")?;
                    match fact.as_str() {
                        "max_lanes" => max_lanes = Some(self.parse_level_count(&fact)?),
                        "lanes" => lanes = Some(self.parse_level_count(&fact)?),
                        "memory" => {
                            memory = Some(match &self.advance().kind {
                                TokenType::Identifier("cta") => crate::syntax::Scope::Cta,
                                TokenType::Identifier("thread") => crate::syntax::Scope::Thread,
                                other => {
                                    return Err(self.error(&format!(
                                        "`memory:` of a level expects `cta` or `thread`, got {:?}",
                                        other
                                    )))
                                }
                            })
                        }
                        other => {
                            return Err(self.error(&format!(
                                "A level has `max_lanes`, `lanes` and `memory`, not `{other}`"
                            )))
                        }
                    }
                    if !self.match_token(&TokenType::Comma) {
                        break;
                    }
                }
                self.consume(
                    &TokenType::RightParen,
                    "Expected ')' after the facts of a level",
                )?;
            }
            entries.push((name, max_lanes, lanes, memory));
            if !self.match_token(&TokenType::Comma) {
                break;
            }
        }
        self.consume(&TokenType::RightBracket, "Expected ']' after the levels")?;
        if !(2..=3).contains(&entries.len()) {
            return Err(self.error(&format!(
                "`levels:` has {} entries. It needs two (blocks and lanes) or three (blocks, \
                 subgroups and lanes)",
                entries.len()
            )));
        }
        let last = entries.len() - 1;
        let mut levels: Vec<crate::arch::Level> = Vec::new();
        for (i, (name, max_lanes, lanes, memory)) in entries.into_iter().enumerate() {
            let kind = match i {
                0 => LevelKind::Blocks,
                i if i == last => LevelKind::Lanes,
                _ => LevelKind::Subgroups,
            };
            if levels.iter().any(|l| l.name == name) {
                return Err(self.error(&format!("`levels:` names `{name}` twice")));
            }
            match kind {
                LevelKind::Blocks if max_lanes.is_none() => {
                    return Err(self.error(&format!(
                        "`{name}` is the block level, so it needs `max_lanes:`"
                    )))
                }
                LevelKind::Subgroups if lanes.is_none() => {
                    return Err(self.error(&format!(
                        "`{name}` is the subgroup level, so it needs `lanes:`"
                    )))
                }
                _ => {}
            }
            if max_lanes.is_some() && kind != LevelKind::Blocks {
                return Err(self.error(&format!(
                    "Only the first level, the block level, has `max_lanes:`, not `{name}`"
                )));
            }
            if lanes.is_some() && kind != LevelKind::Subgroups {
                return Err(self.error(&format!(
                    "Only a middle level, the subgroup level, has `lanes:`, not `{name}`"
                )));
            }
            levels.push(crate::arch::Level {
                name,
                kind,
                max_lanes,
                lanes,
                memory,
            });
        }
        Ok(levels)
    }

    fn parse_level_count(&mut self, fact: &str) -> ParseResult<'a, u64> {
        match &self.advance().kind {
            TokenType::Number(n) => match n.parse::<u64>() {
                Ok(v) if v > 0 => Ok(v),
                _ => Err(self.error(&format!("`{fact}:` expects a count above 0, got {n}"))),
            },
            other => Err(self.error(&format!("`{fact}:` expects a count, got {:?}", other))),
        }
    }

    /// A `levels:` stays within what its arch can launch, when its code generator can launch them.
    fn check_levels_for_arch(
        &self,
        levels: &[crate::arch::Level],
        arch: Option<&str>,
    ) -> ParseResult<'a, ()> {
        let Some((max, size)) = arch
            .and_then(crate::arch::DeviceTarget::from_arch)
            .and_then(crate::arch::DeviceTarget::launch_limits)
        else {
            return Ok(());
        };
        let arch = arch.unwrap_or_default();
        for l in levels {
            if let Some(n) = l.max_lanes {
                if n > max {
                    return Err(self.error(&format!(
                        "`max_lanes: {n}` is more than a block of `{arch}` can have, which is {max}"
                    )));
                }
            }
            if let Some(n) = l.lanes {
                if n != size {
                    return Err(self.error(&format!(
                        "`lanes: {n}`: a subgroup of `{arch}` has {size} lanes"
                    )));
                }
            }
        }
        Ok(())
    }

    /// `Memory <Name> { within:, capacity:, bandwidth:, managed:, granule: }` -- a first-class
    /// memory-space declaration. Every field is optional except the name. Returned as a
    /// `MemoryDecl` on the AST (no global registration, unlike `parse_topology_decl`).
    pub(crate) fn parse_memory_decl(&mut self) -> ParseResult<'a, crate::syntax::MemoryDecl> {
        self.consume(&TokenType::Memory, "Expected 'Memory'")?;
        let place_span = self.next_span();
        let name = match &self.advance().kind {
            TokenType::Identifier(s) => crate::symbol::Symbol::from(*s),
            _ => return Err(self.error("Expected a name after 'Memory'")),
        };
        self.consume(&TokenType::LeftBrace, "Expected '{' in memory declaration")?;

        let mut parent: Option<MemorySpace> = None;
        let mut capacity: Option<crate::syntax::ByteSize> = None;
        let mut bandwidth: Option<crate::syntax::Bandwidth> = None;
        let mut clock_hz: Option<u64> = None;
        let mut replicas: Option<u64> = None;
        let mut numa_node: Option<u64> = None;
        let mut managed = crate::syntax::Management::default();
        let mut granule: Option<crate::syntax::ByteSize> = None;
        let mut alignment: Option<crate::syntax::ByteSize> = None;
        let mut scope: Option<crate::syntax::Scope> = None;
        let mut overcommit = false;
        let mut crossing = crate::syntax::Crossing::default();

        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            let field = match &self.advance().kind {
                TokenType::Identifier(s) => s.to_string(),
                other => {
                    return Err(
                        self.error(&format!("Expected a memory field name, got {:?}", other))
                    )
                }
            };
            // `overcommit` is a bare flag (no `: value`).
            if field == "overcommit" {
                overcommit = true;
                self.match_token(&TokenType::Comma);
                continue;
            }
            self.consume(&TokenType::Colon, "Expected ':' after memory field")?;
            match field.as_str() {
                "within" => parent = Some(self.parse_memory_space()?),
                "scope" => {
                    let s = match &self.advance().kind {
                        TokenType::Identifier(s) => s.to_string(),
                        other => {
                            return Err(self.error(&format!(
                                "`scope:` expects device/sm/cta/thread, got {:?}",
                                other
                            )))
                        }
                    };
                    scope = Some(match s.as_str() {
                        "device" => crate::syntax::Scope::Device,
                        "sm" => crate::syntax::Scope::Sm,
                        "cta" => crate::syntax::Scope::Cta,
                        "thread" => crate::syntax::Scope::Thread,
                        other => {
                            return Err(self.error(&format!(
                                "`scope:` expects device/sm/cta/thread, got '{}'",
                                other
                            )))
                        }
                    });
                }
                "capacity" => capacity = Some(self.parse_byte_size()?),
                "granule" => granule = Some(self.parse_byte_size()?),
                "alignment" => {
                    let size = self.parse_byte_size()?;
                    if !size.0.is_power_of_two() {
                        return Err(self.error(&format!(
                            "`alignment:` must be a power of two bytes, got {} bytes",
                            size.0
                        )));
                    }
                    alignment = Some(size);
                }
                "bandwidth" => bandwidth = Some(self.parse_bandwidth()?),
                "clock" => clock_hz = Some(self.parse_clock()?),
                "replicas" => replicas = Some(self.parse_count()?),
                "node" => numa_node = Some(self.parse_numa_node()?),
                "crossing" => {
                    let kind = match &self.advance().kind {
                        TokenType::Identifier(s) => s.to_string(),
                        other => {
                            return Err(self.error(&format!(
                                "Expected 'streamed' or 'sequenced' for `crossing:`, got {:?}",
                                other
                            )))
                        }
                    };
                    crossing = match kind.as_str() {
                        "streamed" => crate::syntax::Crossing::Streamed,
                        "sequenced" => crate::syntax::Crossing::Sequenced,
                        other => {
                            return Err(self.error(&format!(
                                "`crossing:` expects 'streamed' or 'sequenced', got '{}'",
                                other
                            )))
                        }
                    };
                }
                "managed" => {
                    let kind = match &self.advance().kind {
                        TokenType::Identifier(s) => s.to_string(),
                        other => {
                            return Err(self.error(&format!(
                                "Expected 'explicit' or 'cached' for `managed:`, got {:?}",
                                other
                            )))
                        }
                    };
                    managed = match kind.as_str() {
                        "explicit" => crate::syntax::Management::Explicit,
                        "cached" => crate::syntax::Management::Cached,
                        other => {
                            return Err(self.error(&format!(
                                "`managed:` expects 'explicit' or 'cached', got '{}'",
                                other
                            )))
                        }
                    };
                }
                other => return Err(self.error(&format!("Unknown memory field '{}'", other))),
            }
            self.match_token(&TokenType::Comma);
        }
        self.consume(
            &TokenType::RightBrace,
            "Expected '}' to close memory declaration",
        )?;

        Ok(crate::syntax::MemoryDecl {
            place: crate::syntax::DeclPlace {
                file: None,
                span: place_span,
            },
            name,
            parent,
            capacity,
            bandwidth,
            clock_hz,
            replicas,
            numa_node,
            managed,
            granule,
            alignment,
            scope,
            overcommit,
            crossing,
            doc_comment: None,
        })
    }

    /// A size literal like `256 KiB`, normalized to bytes.
    ///
    /// SI spellings are decimal, IEC binary. Capacities are usually the IEC case -- a "228 KB"
    /// shared-memory figure is 228 KiB in fact -- so a file should say `KiB` and mean it rather
    /// than rely on the reader knowing which convention the parser picked.
    fn parse_byte_size(&mut self) -> ParseResult<'a, crate::syntax::ByteSize> {
        let mantissa = self.parse_number_text("a byte size")?;
        let unit = self.parse_byte_unit()?;
        Ok(crate::syntax::ByteSize(self.scaled_bytes(&mantissa, unit)?))
    }

    /// A bandwidth literal like `8 TB/s` or `128 B/cyc`.
    ///
    /// SI spellings are decimal and IEC binary (`crate::units`), so a figure copied from a vendor
    /// spec sheet means what the sheet meant. Bandwidth is the case that motivated the rule:
    /// NVIDIA's "3.35 TB/s" is 3.35e12 B/s, and reading `TB` as 2^40 understated every predicted
    /// transfer time by 9%.
    fn parse_bandwidth(&mut self) -> ParseResult<'a, crate::syntax::Bandwidth> {
        let mantissa = self.parse_number_text("a bandwidth")?;
        let unit = self.parse_byte_unit()?;
        let per = self.parse_rate_denominator()?;
        Ok(crate::syntax::Bandwidth {
            bytes: self.scaled_bytes(&mantissa, unit)?,
            per,
        })
    }

    /// A clock literal like `1.98 GHz`, stored in hertz.
    ///
    /// Exists so a `B/cyc` bandwidth can be converted against a `B/s` one exactly. Every fleet
    /// machine mixes the two -- L2 quoted in TB/s, SMEM in B/cyc -- and before this the mixed path
    /// was simply not derivable, which is how the `L2->SMEM` seam went unpriced.
    fn parse_clock(&mut self) -> ParseResult<'a, u64> {
        let mantissa = self.parse_number_text("a clock frequency")?;
        let unit_str = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            other => {
                return Err(self.error(&format!(
                    "Expected a frequency unit ({}) after `clock:`, got {:?}",
                    crate::units::FreqUnit::ALL,
                    other
                )))
            }
        };
        let unit = crate::units::FreqUnit::parse(&unit_str).ok_or_else(|| {
            self.error(&format!(
                "Unknown frequency unit '{}'; expected one of {}",
                unit_str,
                crate::units::FreqUnit::ALL
            ))
        })?;
        crate::units::to_hertz(&mantissa, unit).map_err(|e| {
            self.error(&format!(
                "`clock: {} {}` is not a whole number of hertz ({:?})",
                mantissa, unit_str, e
            ))
        })
    }

    /// A plain positive integer count, for `replicas:`.
    fn parse_count(&mut self) -> ParseResult<'a, u64> {
        let text = self.parse_number_text("a count")?;
        let n: u64 = text.parse().map_err(|_| {
            self.error(&format!(
                "`replicas:` expects a whole number, got '{}'",
                text
            ))
        })?;
        if n == 0 {
            return Err(self.error("`replicas:` must be positive"));
        }
        Ok(n)
    }

    /// A NUMA node number. Unlike `replicas:`, zero is valid and ordinary -- node 0 is the
    /// first node on every machine -- so this cannot borrow `parse_count`, whose whole job is
    /// to reject it. The bound is the dispatch band's, not the hardware's: an id outside it
    /// would alias onto a slice's.
    fn parse_numa_node(&mut self) -> ParseResult<'a, u64> {
        let text = self.parse_number_text("a NUMA node number")?;
        let n: u64 = text
            .parse()
            .map_err(|_| self.error(&format!("`node:` expects a whole number, got '{}'", text)))?;
        if n > crate::arch::NUMA_DISPATCH_MAX_NODE {
            return Err(self.error(&format!(
                "`node: {}` is out of range; the largest node a dispatch id can carry is {}",
                n,
                crate::arch::NUMA_DISPATCH_MAX_NODE
            )));
        }
        Ok(n)
    }

    /// The `/s` or `/cyc` of a rate.
    fn parse_rate_denominator(&mut self) -> ParseResult<'a, crate::syntax::RatePer> {
        self.consume(
            &TokenType::Slash,
            "Expected '/' in bandwidth (e.g. `8 TB/s`)",
        )?;
        let per_str = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            other => {
                return Err(self.error(&format!(
                    "Expected 's' or 'cyc' after '/' in bandwidth, got {:?}",
                    other
                )))
            }
        };
        match per_str.as_str() {
            "s" => Ok(crate::syntax::RatePer::Second),
            "cyc" => Ok(crate::syntax::RatePer::Cycle),
            other => Err(self.error(&format!(
                "bandwidth denominator must be 's' or 'cyc', got '{}'",
                other
            ))),
        }
    }

    /// The value after `transfer A -> B :` — a link bandwidth (`64 GB/s`), a unitless relative
    /// cost (`300`), or `shared` for a memory that both sides address.
    ///
    /// Disambiguated by whether a byte unit follows the number. The only other things that may
    /// follow are the `relaxed`/`sync` markers and a `,`, and no unit spelling collides with those.
    fn parse_edge_cost(&mut self) -> ParseResult<'a, crate::arch::EdgeCost> {
        if matches!(&self.peek().kind, TokenType::Identifier(s) if *s == "shared") {
            self.advance();
            return Ok(crate::arch::EdgeCost::Shared);
        }
        let number = self.peek().clone();
        let mantissa = self.parse_number_text("a transfer cost or link bandwidth")?;
        let is_rate = matches!(
            &self.peek().kind,
            TokenType::Identifier(s) if crate::units::ByteUnit::parse(s).is_some()
        );
        if is_rate {
            let unit = self.parse_byte_unit()?;
            let bytes = self.scaled_bytes(&mantissa, unit)?;
            let per = self.parse_rate_denominator()?;
            if bytes == 0 {
                return Err(self.error_at(&number, "transfer link bandwidth must be positive"));
            }
            Ok(crate::arch::EdgeCost::Rate(crate::syntax::Bandwidth {
                bytes,
                per,
            }))
        } else {
            let cost = mantissa.parse::<u32>().map_err(|_| {
                self.error(&format!(
                    "transfer cost must be a non-negative integer or a link bandwidth \
                     (e.g. `64 GB/s`), got '{mantissa}'"
                ))
            })?;
            Ok(crate::arch::EdgeCost::Fixed(cost))
        }
    }

    /// The source text of a number literal, unparsed.
    ///
    /// Text rather than `f64` so [`crate::units::to_bytes`] can do exact integer arithmetic: `3.35`
    /// is not representable in binary floating point, and a parse-multiply-round pipeline is
    /// correct only for the particular values it happens to be given.
    ///
    /// The spellings are those of a literal in an expression, so `1_048_576` and `0x100000`
    /// are read here too, and come back as plain decimal text.
    fn parse_number_text(&mut self, what: &str) -> ParseResult<'a, String> {
        let literal = match &self.advance().kind {
            TokenType::Number(s) => s.to_string(),
            other => return Err(self.error(&format!("Expected {}, got {:?}", what, other))),
        };
        let (text, suffix) =
            crate::parser::expr::infer_number_literal(&literal).map_err(|e| self.error(&e))?;
        if suffix.is_some() {
            return Err(self.error(&format!("{what} takes no type suffix, got '{literal}'")));
        }
        Ok(text)
    }

    /// Exact mantissa-times-unit, with the failure reported where the reader can see the figure.
    fn scaled_bytes(
        &mut self,
        mantissa: &str,
        unit: crate::units::ByteUnit,
    ) -> ParseResult<'a, u64> {
        crate::units::to_bytes(mantissa, unit).map_err(|e| {
            let why = match e {
                crate::units::UnitError::Malformed => "not a decimal number".to_string(),
                crate::units::UnitError::Overflow => {
                    "too large for a 64-bit byte count".to_string()
                }
                crate::units::UnitError::NotWholeBytes => format!(
                    "not a whole number of bytes ({mantissa} x {} does not divide evenly); \
                     write it in a smaller unit",
                    unit.factor()
                ),
            };
            self.error(&format!("invalid size '{mantissa}': {why}"))
        })
    }

    /// A byte-unit suffix. SI spellings (`GB`) are decimal, IEC (`GiB`) binary -- see
    /// [`crate::units`] for why both exist and why the distinction is enforced.
    fn parse_byte_unit(&mut self) -> ParseResult<'a, crate::units::ByteUnit> {
        let unit = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            other => {
                return Err(self.error(&format!(
                    "Expected a size unit ({}), got {:?}",
                    crate::units::ByteUnit::ALL,
                    other
                )))
            }
        };
        crate::units::ByteUnit::parse(&unit).ok_or_else(|| {
            self.error(&format!(
                "Unknown size unit '{}' (expected {})",
                unit,
                crate::units::ByteUnit::ALL
            ))
        })
    }

    /// The name of a declared struct, enum or trait. The compiler reads the name of a built-in
    /// type, such as `void` or `Matrix`, as that type, so a program cannot declare its own.
    fn expect_type_name(&mut self, msg: &str) -> ParseResult<'a, String> {
        let token = self.peek().clone();
        let name = self.expect_identifier(msg)?;
        if super::types::is_builtin_type_name(&name) {
            return Err(self.error_at(
                &token,
                &format!(
                    "`{name}` is a built-in type, so a program cannot declare a type with this \
                     name. Choose another name."
                ),
            ));
        }
        Ok(name)
    }

    /// Refuse a second struct, enum or trait named `name`; `start` is where it was written. Two
    /// of them used to be accepted, and `name` then meant whichever was found first.
    fn declare_type(
        &self,
        defined_at: &mut std::collections::HashMap<crate::symbol::Symbol, (usize, usize)>,
        name: &crate::symbol::Symbol,
        start: &Token<'a>,
    ) -> ParseResult<'a, ()> {
        // A second definition is a compile error, not a syntax error. The formatter still
        // formats the file.
        if self.recording() {
            return Ok(());
        }
        if let Some((line, column)) = defined_at.get(name) {
            return Err(self.error_at(
                start,
                &format!("the type `{name}` is already defined at {line}:{column}"),
            ));
        }
        defined_at.insert(name.clone(), (start.line, start.column));
        Ok(())
    }

    /// Refuse a second field of a struct, or a second variant of an enum, named `name`. `at` is
    /// where it was written, and `what` is "field" or "variant".
    fn refuse_second_name(
        &self,
        defined_at: &mut std::collections::HashMap<String, (usize, usize)>,
        name: &str,
        at: &Token<'a>,
        what: &str,
        owner: &str,
    ) -> ParseResult<'a, ()> {
        if let Some((line, column)) = defined_at.get(name) {
            return Err(self.error_at(
                at,
                &format!("`{owner}` already has a {what} `{name}`, at {line}:{column}"),
            ));
        }
        defined_at.insert(name.to_string(), (at.line, at.column));
        Ok(())
    }

    /// Whether an attribute names the elements of a struct starts here.
    fn at_elements_attribute(&self) -> bool {
        self.peek().kind == TokenType::Unknown('#')
            && matches!(self.peek_n(1).kind, TokenType::LeftBracket)
            && matches!(&self.peek_n(2).kind, TokenType::Identifier(name) if *name == "elements")
    }

    /// Read the `#[elements(data, len)]` attributes before an item. Any other attribute is left
    /// for the caller to report, so its message can still mention `#[derive(...)]`.
    fn parse_item_attributes(
        &mut self,
    ) -> ParseResult<'a, Option<(crate::syntax::decl::StructElements, Token<'a>)>> {
        let mut elements = None;
        while self.at_elements_attribute() {
            let at = self.peek().clone();
            self.advance();
            self.consume(&TokenType::LeftBracket, "Expected '[' after '#'")?;
            if !matches!(self.peek().kind, TokenType::Identifier("elements")) {
                unreachable!("at_elements_attribute checked the name");
            }
            self.advance();
            self.consume(
                &TokenType::LeftParen,
                "Expected '(' after `elements`: write `#[elements(data, len)]`",
            )?;
            let data = self
                .expect_identifier("Expected the field that points to the elements")?
                .into();
            self.consume(
                &TokenType::Comma,
                "Expected ',' between the element pointer field and the length field",
            )?;
            let len = self
                .expect_identifier("Expected the field that holds the number of elements")?
                .into();
            self.consume(
                &TokenType::RightParen,
                "Expected ')' after the two field names",
            )?;
            self.consume(&TokenType::RightBracket, "Expected ']' after the attribute")?;
            if elements.is_some() {
                return Err(
                    self.error_at(&at, "a struct has one `#[elements(data, len)]` attribute")
                );
            }
            elements = Some((crate::syntax::decl::StructElements { data, len }, at));
        }
        Ok(elements)
    }

    /// Reject an `#[elements(...)]` attribute whose names are not two distinct fields of `name`.
    fn validate_elements_attribute(
        &self,
        name: &crate::symbol::Symbol,
        fields: &[(crate::symbol::Symbol, crate::syntax::types::Type)],
        elements: crate::syntax::decl::StructElements,
        at: &Token<'a>,
    ) -> ParseResult<'a, ()> {
        for field in [&elements.data, &elements.len] {
            if !fields.iter().any(|(f, _)| f == field) {
                return Err(self.error_at(
                    at,
                    &format!(
                        "`#[elements({}, {})]` names `{field}`, but `{name}` has no field `{field}`",
                        elements.data, elements.len
                    ),
                ));
            }
        }
        if elements.data == elements.len {
            return Err(self.error_at(
                at,
                &format!(
                    "`#[elements({0}, {0})]` names one field twice; the elements need a pointer \
                     field and a length field",
                    elements.data
                ),
            ));
        }
        if fields
            .iter()
            .any(|(f, _)| f.as_ref() == crate::syntax::StructElements::PATH)
        {
            return Err(self.error_at(
                at,
                "a struct with `#[elements(...)]` cannot have a field named `elements`, because \
                 `v.elements` names its elements as a place apart from the fields",
            ));
        }
        Ok(())
    }

    pub(crate) fn parse_struct_decl(
        &mut self,
        elements: Option<(crate::syntax::decl::StructElements, Token<'a>)>,
    ) -> ParseResult<'a, StructDecl> {
        self.consume(&TokenType::Struct, "Expected 'struct'")?;
        let place_span = self.next_span();

        let name = self.expect_type_name("Expected struct name")?;

        let generics = self.parse_generic_params()?;

        if self.check(&TokenType::Invariant) {
            return Err(self.error(&format!(
                "an invariant of a struct comes after its last field, inside the braces. Move \
                 this invariant into the braces of `{name}`."
            )));
        }

        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
        let mut fields: Vec<(crate::symbol::Symbol, crate::syntax::types::Type)> = Vec::new();
        let mut field_levels = Vec::new();
        let mut field_at = std::collections::HashMap::new();
        let mut invariants = Vec::new();
        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            if self.match_token(&TokenType::Invariant) {
                let start = self.pos;
                invariants.push(self.parse_expr()?);
                self.refuse_self_in_invariant(start, &name)?;
            } else {
                if !invariants.is_empty() {
                    return Err(self.error(&format!(
                        "a field cannot come after an invariant. Put each field of `{name}` \
                         before its first invariant."
                    )));
                }
                field_levels.push(self.parse_field_level()?);
                let at = self.peek().clone();
                let f_name = self.expect_identifier("Expected field name")?;
                self.refuse_second_name(&mut field_at, &f_name, &at, "field", &name)?;
                self.consume(&TokenType::Colon, "Expected ':'")?;
                let f_type = self.parse_type()?;
                fields.push((f_name.into(), f_type));
            }

            if !self.match_token(&TokenType::Comma) {
                break;
            }
        }
        self.consume(&TokenType::RightBrace, "Expected '}'")?;
        // The checker reads a field of an invariant as `self.<field>`.
        for invariant in &mut invariants {
            crate::syntax::visit_expr_mut(invariant, &mut |e| {
                if let Expr::Identifier(id) = e {
                    if fields.iter().any(|(field, _)| *field == id.name) {
                        let this = Expr::Identifier(IdentifierExpr::new("self".into(), id.span));
                        let member =
                            MemberAccessExpr::new(Box::new(this), id.name.clone(), id.span);
                        *e = Expr::MemberAccess(member);
                    }
                }
            });
        }

        // Remove generic params from scope
        for _ in 0..generics.len() {
            self.generic_params.pop();
        }

        let name: crate::symbol::Symbol = name.into();
        if let Some((elements, at)) = &elements {
            self.validate_elements_attribute(&name, &fields, elements.clone(), at)?;
        }

        Ok(StructDecl {
            place: crate::syntax::DeclPlace {
                file: None,
                span: place_span,
            },
            name,
            generics,
            fields,
            elements: elements.map(|(elements, _)| elements),
            invariants,
            visibility: Visibility::Private,
            field_levels,
            doc_comment: None,
        })
    }

    /// The level of a field, before its name: nothing for a private field, `pub` or `pkg` for
    /// both levels, `pub get` to read with `pub` and change with private, and `pub get pkg set`.
    /// `get`, `set` and `pkg` can still name a field, as in `pub get : u64`.
    fn parse_field_level(&mut self) -> ParseResult<'a, crate::syntax::decl::FieldLevel> {
        use crate::syntax::decl::FieldLevel;
        let word_then_name = |p: &Self, word: &str| {
            p.peek().kind == TokenType::Identifier(word)
                && matches!(p.peek_n(1).kind, TokenType::Identifier(_) | TokenType::Pub)
        };
        let at_level = |p: &Self| {
            p.check(&TokenType::Pub) || word_then_name(p, "pkg") || word_then_name(p, "ws")
        };
        for word in ["get", "set"] {
            if word_then_name(self, word) {
                return Err(self.error(&format!(
                    "`{word}` comes after a level, as in `pub get pkg set len : u64`"
                )));
            }
        }
        if !at_level(self) {
            return Ok(FieldLevel {
                read: Visibility::Private,
                write: Visibility::Private,
            });
        }
        let read = self.parse_field_level_word()?;
        if !word_then_name(self, "get") {
            return Ok(FieldLevel { read, write: read });
        }
        self.advance();
        let mut write = Visibility::Private;
        if at_level(self) && self.peek_n(1).kind == TokenType::Identifier("set") {
            write = self.parse_field_level_word()?;
            self.advance();
            let (r, w) = (level_word(read), level_word(write));
            if write == read {
                return Err(self.error(&format!(
                    "`{r} get {w} set` is the same as `{r}`. Write `{r}` alone"
                )));
            }
            if write > read {
                return Err(self.error(&format!(
                    "the level to change a field cannot be higher than the level to read it, \
                     and `{w}` is higher than `{r}`"
                )));
            }
        }
        Ok(FieldLevel { read, write })
    }

    /// `pub` or `pkg` in the level of a field.
    fn parse_field_level_word(&mut self) -> ParseResult<'a, Visibility> {
        let level = match self.peek().kind {
            TokenType::Pub => Visibility::Public,
            TokenType::Identifier("pkg") => Visibility::Package,
            _ => {
                return Err(self.error(
                    "`ws` needs a workspace group, and Vx has no manifest to declare one yet. \
                     Write `pkg` or `pub`",
                ))
            }
        };
        self.advance();
        Ok(level)
    }

    /// An invariant names the fields of its struct, so a written `self` is an error. `start` is
    /// the position of the first token of the invariant.
    fn refuse_self_in_invariant(&self, start: usize, struct_name: &str) -> ParseResult<'a, ()> {
        let tokens = &self.tokens[start..self.pos];
        for (i, token) in tokens.iter().enumerate() {
            if token.kind != TokenType::Identifier("self") {
                continue;
            }
            let field = match (tokens.get(i + 1), tokens.get(i + 2)) {
                (Some(dot), Some(next)) if dot.kind == TokenType::Dot => match &next.kind {
                    TokenType::Identifier(field) => Some(*field),
                    _ => None,
                },
                _ => None,
            };
            let message = match field {
                Some(field) => format!(
                    "an invariant names a field without `self`. Write `{field}`, not \
                     `self.{field}`."
                ),
                None => format!(
                    "an invariant cannot name `self`. It can name only the fields of \
                     `{struct_name}`."
                ),
            };
            return Err(self.error_at(token, &message));
        }
        Ok(())
    }

    pub(crate) fn parse_enum_decl(&mut self) -> ParseResult<'a, EnumDecl> {
        self.consume(&TokenType::Enum, "Expected 'enum'")?;
        let place_span = self.next_span();

        let name = self.expect_type_name("Expected enum name")?;

        let generics = self.parse_generic_params()?;

        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
        let mut variants: Vec<(
            crate::symbol::Symbol,
            Option<Vec<crate::syntax::types::Type>>,
        )> = Vec::new();
        let mut variant_at = std::collections::HashMap::new();
        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            let at = self.peek().clone();
            let v_name = self.expect_identifier("Expected enum variant name")?;
            self.refuse_second_name(&mut variant_at, &v_name, &at, "variant", &name)?;

            let mut payload = None;
            if self.match_token(&TokenType::LeftParen) {
                let mut types = Vec::new();
                if !self.check(&TokenType::RightParen) {
                    loop {
                        types.push(self.parse_type()?);
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                    }
                }
                self.consume(&TokenType::RightParen, "Expected ')' after enum payload")?;
                payload = Some(types);
            }

            variants.push((v_name.into(), payload));

            if !self.match_token(&TokenType::Comma) {
                break;
            }
        }
        self.consume(&TokenType::RightBrace, "Expected '}'")?;

        // Remove generic params from scope
        for _ in 0..generics.len() {
            self.generic_params.pop();
        }

        Ok(EnumDecl {
            place: crate::syntax::DeclPlace {
                file: None,
                span: place_span,
            },
            name: name.into(),
            generics,
            variants,
            visibility: Visibility::Private,
            doc_comment: None,
        })
    }

    pub(crate) fn parse_extern_block(&mut self) -> ParseResult<'a, Vec<ExternDecl>> {
        let block_start = self.pos;
        // The expansion id of `extern`, so `--no-trusted-code` finds the file that wrote it.
        let first = self.peek().expansion;
        self.consume(&TokenType::Extern, "Expected 'extern'")?;

        // Optional "C" ABI string literal (we ignore it for now but parse it if it exists)
        if let TokenType::StringLiteral(s) = &self.peek().kind {
            if s == "C" {
                self.advance();
            }
        }

        self.consume(&TokenType::LeftBrace, "Expected '{'")?;
        let mut externs = Vec::new();

        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            // As the trait and impl loops do. `std::libc`, `std::alloc`, `std::mmap`,
            // `std::hash_map` and `std::hash_set` contain nothing but declarations, so a
            // doc comment being a parse error here left those modules undocumentable.
            let mut doc_comment: Option<String> = None;
            while let TokenType::DocComment(c) = &self.peek().kind {
                let text = c.to_string();
                if let Some(existing) = &mut doc_comment {
                    existing.push('\n');
                    existing.push_str(&text);
                } else {
                    doc_comment = Some(text);
                }
                self.advance();
            }
            if self.check(&TokenType::RightBrace) || self.check(&TokenType::Eof) {
                break;
            }
            let decl_line = self.peek().line;
            let decl_column = self.peek().column;
            let start = self.pos;
            let visibility = self.parse_visibility()?;
            let is_safe = self.match_token(&TokenType::Safe);
            self.consume(&TokenType::Fn, "Expected 'fn'")?;
            let name = self.expect_identifier("Expected function name")?;
            // `<M : Memory>`: one C function for a pointer into any memory, since the memory
            // never reaches C. Only memory parameters, because a C function has one machine type.
            let generics = self.parse_generic_params()?;
            let mut memories = Vec::new();
            for g in &generics {
                match g {
                    GenericParam::Type { name, bounds }
                        if bounds.len() == 1 && bounds[0].trait_name.as_ref() == "Memory" =>
                    {
                        memories.push(name.clone())
                    }
                    _ => {
                        return Err(self.error(
                            "An extern function can only take memory parameters, as in \
                             `<M : Memory>`",
                        ))
                    }
                }
            }

            let parameters_start = self.pos;
            self.consume(&TokenType::LeftParen, "Expected '('")?;
            let params = self.parse_comma_separated_params(false)?;
            self.consume(&TokenType::RightParen, "Expected ')'")?;
            self.record(RecordedKind::ParameterList, parameters_start);

            self.consume(&TokenType::Arrow, "Expected '->'")?;
            let return_type = self.parse_recorded_return_type()?;
            let ensures =
                self.parse_contract_clauses(&TokenType::Ensures, ClauseKind::Ensures, false)?;
            self.record(RecordedKind::FunctionHeader, start);
            self.consume(&TokenType::Semicolon, "Expected ';'")?;
            self.record(RecordedKind::FunctionDeclaration, start);
            for _ in 0..generics.len() {
                self.generic_params.pop();
            }

            externs.push(ExternDecl {
                visibility,
                name: name.into(),
                is_safe,
                memories,
                params,
                return_type,
                ensures,
                span: Span {
                    line: decl_line,
                    column: decl_column,
                    length: 0,
                    expansion: first,
                },
                file: None,
                package: None,
                doc_comment,
            });
        }
        self.consume(&TokenType::RightBrace, "Expected '}'")?;
        self.record(RecordedKind::ExternBlock, block_start);

        Ok(externs)
    }

    pub(crate) fn parse_trait_decl(&mut self) -> ParseResult<'a, TraitDecl> {
        let block_start = self.pos;
        self.consume(&TokenType::Trait, "Expected 'trait'")?;
        let place_span = self.next_span();
        let name = self.expect_type_name("Expected trait name")?;
        let generics = self.parse_generic_params()?;
        self.consume(&TokenType::LeftBrace, "Expected '{'")?;

        let mut methods = Vec::new();
        let mut assoc_types: Vec<crate::symbol::Symbol> = Vec::new();
        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            // Collected the same way an impl block's are, below. A trait method could not carry
            // one at all before: the loop went straight to `fn` and a `///` was a parse error,
            // which left the traits -- the public surface of every type implementing them --
            // as the one part of the library that could not be documented where it is declared.
            let mut doc_comment: Option<String> = None;
            while let TokenType::DocComment(c) = &self.peek().kind {
                let text = c.to_string();
                if let Some(existing) = &mut doc_comment {
                    existing.push('\n');
                    existing.push_str(&text);
                } else {
                    doc_comment = Some(text);
                }
                self.advance();
            }
            if self.check(&TokenType::RightBrace) || self.check(&TokenType::Eof) {
                break;
            }
            // `type Item;` declares an associated type. The trait's signatures write it as
            // `Self::Item`, and every impl binds it to a type of its own. No bound is accepted
            // yet, so the name is all there is to record.
            if self.match_token(&TokenType::TypeKw) {
                let assoc = self.expect_identifier("Expected an associated type name")?;
                self.consume(
                    &TokenType::Semicolon,
                    "Expected ';' after an associated type declaration",
                )?;
                assoc_types.push(assoc.into());
                continue;
            }
            if self.check(&TokenType::Unsafe) {
                return Err(self.error("`unsafe fn` on a trait method is not supported yet"));
            }
            if self.check(&TokenType::Pub) {
                return Err(
                    self.error("a method of a trait needs no `pub`: it has the level of the trait")
                );
            }
            let start = self.pos;
            self.consume(&TokenType::Fn, "Expected 'fn' in trait")?;
            let method_name = self.expect_identifier("Expected method name")?;
            // The method's own parameters, on top of the trait's. They stay in scope for
            // this signature only, so they are popped once its body or `;` is read.
            let method_generics = self.parse_generic_params()?;
            let parameters_start = self.pos;
            self.consume(&TokenType::LeftParen, "Expected '('")?;
            self.mut_params.clear();
            let params = self.parse_comma_separated_params(false)?;
            let mut_params = std::mem::take(&mut self.mut_params);
            self.consume(&TokenType::RightParen, "Expected ')'")?;
            self.record(RecordedKind::ParameterList, parameters_start);
            self.consume(&TokenType::Arrow, "Expected '->'")?;
            let return_type = self.parse_recorded_return_type()?;
            let ensures =
                self.parse_contract_clauses(&TokenType::Ensures, ClauseKind::Ensures, true)?;
            self.record(RecordedKind::FunctionHeader, start);
            // A trait method is either a requirement, ending in `;`, or a default, whose body
            // an impl inherits unless it writes its own.
            let default_body = if self.match_token(&TokenType::LeftBrace) {
                let mut body = Vec::new();
                self.parse_function_body(&mut body)?;
                self.consume(
                    &TokenType::RightBrace,
                    "Expected '}' after trait method body",
                )?;
                return_the_trailing_expression(&mut body);
                Some(body)
            } else {
                self.consume(
                    &TokenType::Semicolon,
                    "Expected ';' or a default body after a trait method signature",
                )?;
                None
            };
            self.record(RecordedKind::FunctionDeclaration, start);
            for _ in 0..method_generics.len() {
                self.generic_params.pop();
            }
            methods.push(MethodSignature {
                name: method_name.into(),
                generics: method_generics,
                params,
                mut_params,
                return_type,
                ensures,
                default_body,
                doc_comment,
            });
        }
        self.consume(&TokenType::RightBrace, "Expected '}'")?;
        self.record(RecordedKind::TraitBlock, block_start);

        for _ in 0..generics.len() {
            self.generic_params.pop();
        }

        Ok(TraitDecl {
            place: crate::syntax::DeclPlace {
                file: None,
                span: place_span,
            },
            name: name.into(),
            generics,
            methods,
            assoc_types,
            visibility: Visibility::Private,
            sealed: false,
        })
    }

    pub(crate) fn parse_impl_block(&mut self) -> ParseResult<'a, ImplBlock> {
        let block_start = self.pos;
        // The expansion id of `impl`, so `--no-trusted-code` finds the file that wrote it.
        let place_span = Span {
            expansion: self.peek().expansion,
            ..self.next_span()
        };
        self.consume(&TokenType::Impl, "Expected 'impl'")?;

        // `impl <4 x f64> { .. }`: a number after the `<` starts a vector type, not the list of
        // generic parameters.
        let vector_target = self.check(&TokenType::LeftAngle)
            && matches!(self.peek_n(1).kind, TokenType::Number(_));
        let generics = if vector_target {
            Vec::new()
        } else {
            self.parse_generic_params()?
        };

        // `impl<T> Transfer ...` reaches here (the dispatch only looks one token past `impl`, so
        // a generic list hides the trait name). Without this check, `parse_type` consumes
        // `Transfer` as an ordinary trait name and the error lands somewhere in the header,
        // while the actual offender is never named.
        //
        // A lowering is instantiated per EDGE, not per type, so a type parameter has nothing to
        // bind to -- the same reason a generic `fn` inside a lowering body is refused (E6015).
        let generic_transfer = self.check(&TokenType::Transfer)
            || matches!(&self.peek().kind, TokenType::Identifier(s) if &**s == "Transfer");
        if !generics.is_empty() && generic_transfer {
            return Err(self.error(
                "'impl Transfer' does not take generic parameters; a transfer lowering is \
                 declared per edge, for one machine \
                 (`impl Transfer<Memory::A, Memory::B> for Topology::X { ... }`)",
            ));
        }

        // Either `impl Trait for Type` or `impl Type`
        let mut trait_name = None;
        let mut trait_args: Vec<Type> = Vec::new();

        // Since we don't have lookahead to distinguish `impl Trait for Type` from `impl Type`,
        // if we see `Identifier` followed by `for`, it's a trait. Otherwise it's a type.
        // Note: parse_type handles `Struct(name)`, which is an identifier!
        // We can just peek ahead.
        let mut target_token = self.peek().clone();
        let parsed_type = self.parse_type()?;
        let target_type = if self.check(&TokenType::For) {
            self.advance(); // consume 'for'
            target_token = self.peek().clone();
            if let Type::Struct(name, _) = parsed_type {
                trait_name = Some(name);
            } else if let Type::GenericInstance(inner, args) = parsed_type {
                if let Type::Struct(name, _) = *inner {
                    trait_name = Some(name);
                    trait_args = args;
                } else {
                    return Err(self.error("Expected trait name before 'for'"));
                }
            } else {
                return Err(self.error("Expected trait name before 'for'"));
            }
            self.parse_type()?
        } else {
            parsed_type
        };
        // No method call finds a method of an impl for `&T` or `*mut T`.
        if let Type::Borrow { inner, .. } | Type::Ref(inner, _) | Type::Pointer(inner, ..) =
            &target_type
        {
            let header = match &trait_name {
                Some(t) => format!("impl {t} for {inner}"),
                None => format!("impl {inner}"),
            };
            return Err(self.error_at(
                &target_token,
                &format!(
                    "an impl is for a type, not for a reference or a raw pointer to it. Write \
                     `{header}`"
                ),
            ));
        }

        self.consume(&TokenType::LeftBrace, "Expected '{' after impl target")?;
        let outer_self = self.impl_self.replace(target_type.clone());
        let mut methods = Vec::new();
        let mut assoc_bindings: Vec<(crate::symbol::Symbol, Type)> = Vec::new();
        // The `pub { }` or `pkg { }` block that the parser is in, and its first token.
        let mut block: Option<(Visibility, Token<'a>)> = None;
        while (block.is_some() || !self.check(&TokenType::RightBrace))
            && !self.check(&TokenType::Eof)
        {
            let mut doc_comment: Option<String> = None;
            while let TokenType::DocComment(c) = &self.peek().kind {
                let text = c.to_string();
                if let Some(existing) = &mut doc_comment {
                    existing.push('\n');
                    existing.push_str(&text);
                } else {
                    doc_comment = Some(text);
                }
                self.advance();
            }

            if block.is_some() && self.match_token(&TokenType::RightBrace) {
                block = None;
                continue;
            }
            if self.at_level_block() {
                if trait_name.is_some() {
                    return Err(self.error(
                        "a method of a trait impl has the level of the trait, so it cannot be \
                         in a block with a level",
                    ));
                }
                let open = self.peek().clone();
                let level = self.parse_level_block_start(
                    block.as_ref().map(|(level, _)| *level),
                    doc_comment.is_some(),
                )?;
                block = Some((level, open));
                continue;
            }

            // `type Item = i64;` binds one of the trait's associated types.
            if self.match_token(&TokenType::TypeKw) {
                let assoc = self.expect_identifier("Expected an associated type name")?;
                self.consume(
                    &TokenType::Equals,
                    "Expected '=' after an associated type name",
                )?;
                let bound = self.parse_type()?;
                self.consume(
                    &TokenType::Semicolon,
                    "Expected ';' after an associated type binding",
                )?;
                assoc_bindings.push((assoc.into(), bound));
                continue;
            }

            let pub_token = self.peek().clone();
            let visibility = self.parse_visibility()?;
            if visibility != Visibility::Private && trait_name.is_some() {
                return Err(self.error_at(
                    &pub_token,
                    "a method of a trait impl needs no `pub`: the trait makes it public",
                ));
            }
            let mut method = self.parse_function()?;
            // The checker gives a method of a trait impl the level of its trait and its impl.
            // `Public` here keeps it out of internal linkage, because other files call it.
            method.visibility = if trait_name.is_some() {
                Visibility::Public
            } else {
                self.level_in_block(
                    visibility,
                    block.as_ref().map(|(level, _)| *level),
                    &pub_token,
                )?
            };
            method.doc_comment = doc_comment;
            // A method of a generic impl block has the block's parameters in scope, so the
            // method is generic too even when it declares none of its own. Saying so here is
            // what makes the declaration-time body check skip it, exactly as it already skips
            // a generic free function: `T` has no methods until the impl is instantiated, and
            // the instantiated copy is what gets checked. A parameter the method declares
            // itself shadows the block's.
            let own: Vec<String> = method
                .generics
                .iter()
                .map(|g| g.name().to_string())
                .collect();
            let mut in_scope: Vec<GenericParam> = generics
                .iter()
                .filter(|g| !own.iter().any(|n| n == g.name()))
                .cloned()
                .collect();
            in_scope.append(&mut method.generics);
            method.generics = in_scope;
            methods.push(method);
        }
        if let Some((level, open)) = block {
            return Err(self.error_at(
                &open,
                &format!("this `{} {{` block has no `}}`", level_word(level)),
            ));
        }
        self.consume(&TokenType::RightBrace, "Expected '}'")?;
        self.record(RecordedKind::ImplBlock, block_start);
        self.impl_self = outer_self;

        for _ in 0..generics.len() {
            self.generic_params.pop();
        }

        Ok(ImplBlock {
            place: crate::syntax::DeclPlace {
                file: None,
                span: place_span,
            },
            generics,
            trait_name,
            trait_args,
            target_type,
            methods,
            assoc_bindings,
            copied_defaults: Vec::new(),
            is_unsafe: false,
            is_extern: false,
            visibility: Visibility::Public,
        })
    }

    pub(crate) fn parse_import_decl(&mut self) -> ParseResult<'a, ImportDecl> {
        self.consume(&TokenType::Import, "Expected 'import'")?;
        let mut path = Vec::new();
        loop {
            let ident = self.expect_identifier("Expected identifier in import path")?;
            path.push(ident.into());
            if self.match_token(&TokenType::DoubleColon) {
                continue;
            } else {
                break;
            }
        }
        self.consume(&TokenType::Semicolon, "Expected ';' after import path")?;
        Ok(ImportDecl { path })
    }

    pub(crate) fn parse_macro_def(&mut self) -> ParseResult<'a, MacroDefDecl> {
        let span_start_line = self.peek().line;
        let span_start_column = self.peek().column;
        self.consume(&TokenType::MacroRules, "Expected 'macro_rules!'")?;

        let name = self.expect_identifier("Expected macro name")?;

        self.consume(&TokenType::LeftBrace, "Expected '{' for macro rules body")?;

        let mut rules = Vec::new();
        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            // Matcher: ( ... )
            self.consume(&TokenType::LeftParen, "Expected '(' for macro matcher")?;
            let mut matcher = Vec::new();
            while !self.check(&TokenType::RightParen) && !self.check(&TokenType::Eof) {
                matcher.push(self.parse_token_tree()?);
            }
            self.consume(&TokenType::RightParen, "Expected ')' for macro matcher")?;

            self.consume(&TokenType::FatArrow, "Expected '=>' after macro matcher")?;

            // Transcriber: { ... }
            self.consume(&TokenType::LeftBrace, "Expected '{' for macro transcriber")?;
            let mut transcriber = Vec::new();
            while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                transcriber.push(self.parse_token_tree()?);
            }
            self.consume(&TokenType::RightBrace, "Expected '}' for macro transcriber")?;

            // Optional semicolon after a rule
            if self.check(&TokenType::Semicolon) {
                self.advance();
            }

            rules.push(MacroRule {
                matcher,
                transcriber,
            });
        }
        self.consume(
            &TokenType::RightBrace,
            "Expected '}' after macro rules body",
        )?;

        Ok(MacroDefDecl {
            name: name.into(),
            rules,
            span: Span {
                line: span_start_line,
                column: span_start_column,
                length: 0,
                expansion: self.expansion(),
            },
        })
    }

    /// An identifier immediately followed by `!`, where an item is expected. Adjacency is
    /// what a macro call is: `foo !()` is not one, the same rule the statement parser applies.
    fn at_item_macro_call(&self) -> bool {
        let name = self.peek();
        let bang = self.peek_n(1);
        matches!(name.kind, TokenType::Identifier(_))
            && matches!(bang.kind, TokenType::Bang)
            && bang.line == name.line
            && bang.column == name.column + name.length
    }

    /// `stamp_impl!(i32);` in item position. The call is recorded whole -- the arguments stay
    /// an unparsed token tree -- because what it expands to is decided by the macro's rules,
    /// not by this parser.
    fn parse_item_macro_call(&mut self) -> ParseResult<'a, crate::syntax::stmt::MacroCallStmt> {
        let span = self.next_span();
        let name = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            other => {
                return Err(self.error(&format!("Expected a macro name, found {:?}", other)));
            }
        };
        self.advance(); // the `!`
        let token_tree = self.parse_token_tree()?;
        let mut block_tree = None;
        if self.check(&TokenType::LeftBrace) {
            block_tree = Some(self.parse_token_tree()?);
        }
        let has_semi = self.match_token(&TokenType::Semicolon);
        // A macro call outside a function has no variables in scope.
        Ok(crate::syntax::stmt::MacroCallStmt {
            name: name.into(),
            token_tree,
            block_tree,
            has_semi,
            span,
            locals: Vec::new(),
        })
    }

    /// `const NAME :` at the top level. `const` is not a keyword, because `*const T` spells
    /// a pointer with it, so the name and colon after it are what mark the item.
    fn at_const_item(&self) -> bool {
        self.at_const_item_at(0)
    }

    /// Whether `const NAME :` starts `n` tokens ahead.
    fn at_const_item_at(&self, n: usize) -> bool {
        matches!(&self.peek_n(n).kind, TokenType::Identifier(s) if &**s == "const")
            && matches!(self.peek_n(n + 1).kind, TokenType::Identifier(_))
            && matches!(self.peek_n(n + 2).kind, TokenType::Colon)
    }

    /// `const NAME : T = value;`
    fn parse_const_item(&mut self) -> ParseResult<'a, crate::syntax::ConstDecl> {
        let keyword = self.advance().clone();
        let name = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            _ => return Err(self.error("Expected a name after 'const'")),
        };
        self.consume(
            &TokenType::Colon,
            "Expected ':' and a type after the const's name",
        )?;
        let ty = self.parse_type()?;
        self.consume(&TokenType::Equals, "Expected '=' and a value")?;
        let expr = self.parse_expr()?;
        self.consume(&TokenType::Semicolon, "Expected ';'")?;
        Ok(crate::syntax::ConstDecl {
            name: name.into(),
            ty,
            expr,
            span: Span {
                line: keyword.line,
                column: keyword.column,
                length: keyword.length,
                expansion: self.expansion(),
            },
            visibility: Visibility::Private,
            file: None,
            doc_comment: None,
        })
    }

    pub fn parse(&mut self) -> ParseResult<'a, Program> {
        let mut imports = Vec::new();
        let mut externs = Vec::new();
        let mut topologies = Vec::new();
        let mut memories = Vec::new();
        let mut structs = Vec::new();
        let mut enums = Vec::new();
        let mut traits = Vec::new();
        let mut impls = Vec::new();
        let mut functions = Vec::new();
        // Where each function was written, to report a second one with the same name.
        let mut defined_at: std::collections::HashMap<crate::symbol::Symbol, (usize, usize)> =
            std::collections::HashMap::new();
        // The same for each struct, enum and trait, which share one namespace.
        let mut type_defined_at: std::collections::HashMap<crate::symbol::Symbol, (usize, usize)> =
            std::collections::HashMap::new();
        let mut consts = Vec::new();
        let mut macros = Vec::new();
        let mut transfer_impls = Vec::new();
        let mut item_macros = Vec::new();
        // The `pub { }` or `pkg { }` block that the parser is in, and its first token.
        let mut block: Option<(Visibility, Token<'a>)> = None;
        while !self.check(&TokenType::Eof) {
            let mut doc_comment: Option<String> = None;
            while let TokenType::DocComment(c) = &self.peek().kind {
                let text = c.to_string();
                if let Some(existing) = &mut doc_comment {
                    existing.push('\n');
                    existing.push_str(&text);
                } else {
                    doc_comment = Some(text);
                }
                self.advance();
            }

            let attributes = self.parse_item_attributes()?;
            if let Some((_, at)) = &attributes {
                if (block.is_some() && self.check(&TokenType::RightBrace)) || self.at_level_block()
                {
                    return Err(self.error_at(at, "`#[elements(...)]` applies only to a struct"));
                }
            }

            if block.is_some() && self.match_token(&TokenType::RightBrace) {
                block = None;
                continue;
            }
            if self.at_level_block() {
                let open = self.peek().clone();
                let level = self.parse_level_block_start(
                    block.as_ref().map(|(level, _)| *level),
                    doc_comment.is_some(),
                )?;
                block = Some((level, open));
                continue;
            }
            let block_level = block.as_ref().map(|(level, _)| *level);
            if let Some(level) = block_level {
                let a_function = self.at_fn_start()
                    || self.at_extern_fn()
                    || self.check(&TokenType::Pub)
                    || self.at_level_word("pkg")
                    || self.at_level_word("ws")
                    || (self.check(&TokenType::Unsafe)
                        && matches!(
                            self.peek_n(1).kind,
                            TokenType::Fn | TokenType::Pub | TokenType::Identifier("pkg")
                        ));
                if self.at_impl_level() || (!a_function && !self.at_type_item(0)) {
                    return Err(self.error(&format!(
                        "a `{} {{ }}` block can hold only functions, structs, enums, traits and \
                         constants",
                        level_word(level)
                    )));
                }
            }
            // The level of a struct, an enum, a trait or a constant. A function reads its own.
            let item_start = self.peek().clone();
            let written = if self.at_type_item_level() {
                self.parse_visibility()?
            } else {
                Visibility::Private
            };
            let type_level = self.level_in_block(written, block_level, &item_start)?;
            let impl_level = if self.at_impl_level() {
                Some(self.parse_impl_level()?)
            } else {
                None
            };
            if let Some((_, at)) = &attributes {
                if !self.check(&TokenType::Struct) {
                    return Err(self.error_at(at, "`#[elements(...)]` applies only to a struct"));
                }
            }

            if self.check(&TokenType::Import) {
                imports.push(self.parse_import_decl()?);
            } else if self.check(&TokenType::MacroRules) {
                macros.push(self.parse_macro_def()?);
            } else if self.check(&TokenType::Extern)
                && matches!(self.peek_n(1).kind, TokenType::Unsafe)
                && matches!(self.peek_n(2).kind, TokenType::Impl)
            {
                return Err(self.error("write `unsafe extern impl`, not `extern unsafe impl`"));
            } else if self.check(&TokenType::Extern)
                && matches!(self.peek_n(1).kind, TokenType::Impl)
            {
                self.advance();
                let mut ib = self.parse_impl_block()?;
                ib.is_extern = true;
                self.set_impl_level(&mut ib, impl_level.as_ref())?;
                impls.push(ib);
            } else if self.check(&TokenType::Extern) && !self.at_extern_fn() {
                let mut at = self.peek().clone();
                let block = self.parse_extern_block()?;
                // A C function keeps its name, so a Vx function cannot share it.
                for e in block.iter().filter(|_| !self.recording()) {
                    if let Some((line, column)) = defined_at.get(&e.name) {
                        (at.line, at.column) = (e.span.line, e.span.column);
                        return Err(self.error_at(
                            &at,
                            &format!("`{}` is already defined at {line}:{column}", e.name),
                        ));
                    }
                }
                externs.extend(block);
            } else if self.peek().kind == TokenType::Identifier("sealed")
                && matches!(
                    self.peek_n(1).kind,
                    TokenType::Pub | TokenType::Identifier("pkg") | TokenType::Identifier("ws")
                )
                && self.peek_n(2).kind == TokenType::Trait
            {
                return Err(self.error("write `pub sealed trait`: the level comes first"));
            } else if self.check(&TokenType::Trait) || self.at_sealed_trait(0) {
                let start = self.peek().clone();
                let sealed = self.at_sealed_trait(0);
                if sealed {
                    self.advance();
                }
                let mut t = self.parse_trait_decl()?;
                self.declare_type(&mut type_defined_at, &t.name, &start)?;
                if sealed && type_level != Visibility::Public {
                    return Err(self.error_at(
                        &start,
                        "`sealed` needs `pub`: a file that cannot name the trait cannot implement \
                         it either. Write `pub sealed trait`, or remove `sealed`",
                    ));
                }
                t.visibility = type_level;
                t.sealed = sealed;
                traits.push(t);
            } else if self.check(&TokenType::Unsafe)
                && matches!(self.peek_n(1).kind, TokenType::Impl)
            {
                self.advance();
                let mut ib = self.parse_impl_block()?;
                ib.is_unsafe = true;
                self.set_impl_level(&mut ib, impl_level.as_ref())?;
                impls.push(ib);
            } else if self.check(&TokenType::Unsafe)
                && matches!(self.peek_n(1).kind, TokenType::Extern)
                && matches!(self.peek_n(2).kind, TokenType::Impl)
            {
                self.advance();
                self.advance();
                let mut ib = self.parse_impl_block()?;
                ib.is_unsafe = true;
                ib.is_extern = true;
                self.set_impl_level(&mut ib, impl_level.as_ref())?;
                impls.push(ib);
            } else if self.check(&TokenType::Impl) {
                // `impl Transfer<Memory::A, Memory::B> for Topology::X { ... }` is a transfer
                // lowering, not an ordinary trait impl. The trait name `Transfer` is reserved for
                // it, so one token of lookahead separates the two: any `impl Transfer...` is a
                // lowering, and `parse_transfer_impl` reports what is wrong with the rest of the
                // header. Reserving the name is what makes this a one-token decision -- before
                // Vx#353 the deciding difference between a lowering and a trait impl was the
                // capital letter in `Transfer` versus the `transfer` keyword.
                let is_transfer_impl = matches!(
                    &self.peek_n(1).kind,
                    TokenType::Identifier(s) if &**s == "Transfer"
                ) || matches!(self.peek_n(1).kind, TokenType::Transfer);
                if let (true, Some((at, _))) = (is_transfer_impl, &impl_level) {
                    return Err(self.error_at(at, "a transfer lowering takes no level"));
                } else if is_transfer_impl {
                    let mut t = self.parse_transfer_impl()?;
                    t.doc_comment = doc_comment;
                    transfer_impls.push(t);
                } else {
                    let mut ib = self.parse_impl_block()?;
                    self.set_impl_level(&mut ib, impl_level.as_ref())?;
                    impls.push(ib);
                }
            } else if self.check(&TokenType::Struct) {
                let start = self.peek().clone();
                let mut s = self.parse_struct_decl(attributes)?;
                self.declare_type(&mut type_defined_at, &s.name, &start)?;
                s.visibility = type_level;
                s.doc_comment = doc_comment;
                structs.push(s);
            } else if self.check(&TokenType::Enum) {
                let start = self.peek().clone();
                let mut e = self.parse_enum_decl()?;
                self.declare_type(&mut type_defined_at, &e.name, &start)?;
                e.visibility = type_level;
                e.doc_comment = doc_comment;
                enums.push(e);
            } else if self.at_const_item() {
                let mut c = self.parse_const_item()?;
                c.visibility = type_level;
                c.doc_comment = doc_comment;
                consts.push(c);
            } else if self.at_fn_start()
                || self.check(&TokenType::Pub)
                || self.at_level_word("pkg")
                || self.at_level_word("ws")
                || self.at_extern_fn()
                || (self.check(&TokenType::Unsafe)
                    && matches!(
                        self.peek_n(1).kind,
                        TokenType::Pub | TokenType::Identifier("pkg")
                    ))
            {
                let start = self.peek().clone();
                let written = self.parse_visibility()?;
                let has_level = written != Visibility::Private;
                let visibility = self.level_in_block(written, block_level, &start)?;
                let exported = self.at_extern_fn() && self.match_token(&TokenType::Extern);
                if has_level && !self.at_fn_start() {
                    return Err(self.error(
                        "Expected `fn`, `struct`, `enum`, `trait` or `const` after a level",
                    ));
                }
                let mut f = self.parse_function()?;
                // C calls `main` with `argc` and `argv`, whatever types its parameters name. Only
                // the `main` that `give_main_its_root` writes takes them, so a program never
                // reads them as other types.
                if takes_parameters_without_a_root(&f) && !self.recording() {
                    return Err(self.error_at(
                        &start,
                        "A `main` without a `Root` cannot take parameters. To read the command \
                         line, write `fn main(root : Root, args : Vec<String>) -> i32`",
                    ));
                }
                // A generic function becomes one copy per type, each with its own name, so
                // there is no single name to export.
                if exported && !f.generics.is_empty() && !self.recording() {
                    return Err(self.error_at(&start, "a generic function cannot be `extern`"));
                }
                f.visibility = visibility;
                f.exported = exported;
                f.doc_comment = doc_comment;
                // Vx has no overloading: a second `fn foo` replaced the first without a word.
                let earlier = defined_at.get(&f.name).copied().or_else(|| {
                    let e = externs.iter().find(|e: &&ExternDecl| e.name == f.name)?;
                    Some((e.span.line, e.span.column))
                });
                if let Some((line, column)) = earlier.filter(|_| !self.recording()) {
                    return Err(self.error_at(
                        &start,
                        &format!("`{}` is already defined at {line}:{column}", f.name),
                    ));
                }
                defined_at.insert(f.name.clone(), (start.line, start.column));
                functions.push(f);
            } else if self.check(&TokenType::Topology) {
                // `Topology <Name> { memory: Memory::X, visible: [Memory::Y, ...] }` declares a
                // user-defined topology. Its descriptor is carried on the AST (`Program.topologies`),
                // like a memory space -- no global registry -- and seeded into the per-compilation
                // cost graph by sema.
                topologies.push(self.parse_topology_decl()?);
            } else if self.check(&TokenType::Memory) {
                // `Memory <Name> { within:, capacity:, bandwidth:, managed:, granule: }` declares
                // a first-class memory space. The full descriptor is stored on the AST (not a
                // global registry); sema indexes it via `GlobalAstEnv`.
                let mut m = self.parse_memory_decl()?;
                m.doc_comment = doc_comment;
                memories.push(m);
            } else if self.at_item_macro_call() {
                // `stamp_impl!(i32);` where an item goes. What it expands to is not known until
                // macro expansion runs, so it is recorded and replaced there.
                item_macros.push(self.parse_item_macro_call()?);
            } else if self.peek().kind == TokenType::Unknown('#') {
                return Err(self.error(&self.attribute_message()));
            } else if self.peek().kind == TokenType::Unknown('"') {
                return Err(self.error(super::UNCLOSED_STRING));
            } else if self.peek().kind == TokenType::Identifier("use") {
                // A Rust programmer writes `use core::option::Option;` first. Vx has `import`,
                // and it takes a module path, so the message does not repeat the user's path.
                return Err(self.error(
                    "Vx has no `use`: write `import` with a module path, as in `import core::option;`",
                ));
            } else {
                return Err(self.error(&format!(
                    "Unexpected token at top level: {:?}",
                    self.peek().kind
                )));
            }
        }
        if let Some((level, open)) = block {
            return Err(self.error_at(
                &open,
                &format!("this `{} {{` block has no `}}`", level_word(level)),
            ));
        }
        // Tuple syntax stands for `core::tuple`'s structs, so it brings that module with it.
        if self.uses_tuples
            && !imports.iter().any(|i: &ImportDecl| {
                i.path.len() == 2 && &*i.path[0] == "core" && &*i.path[1] == "tuple"
            })
        {
            imports.push(ImportDecl {
                path: vec!["core".into(), "tuple".into()],
            });
        }
        // `Distinct::check(t)` and `DisjointRanges::check(t)` call functions in `core::distinct`.
        if self.uses_distinct_check
            && !imports.iter().any(|i: &ImportDecl| {
                i.path.len() == 2 && &*i.path[0] == "core" && &*i.path[1] == "distinct"
            })
        {
            imports.push(ImportDecl {
                path: vec!["core".into(), "distinct".into()],
            });
        }
        // `==` with a string literal is a call of `core::c_str`'s `c_str_equals`, so it brings
        // that module with it. The module itself compares no literals, so it does not import
        // itself.
        let compares_text = functions
            .iter()
            .chain(impls.iter().flat_map(|i: &ImplBlock| i.methods.iter()))
            .any(|f: &Function| {
                crate::syntax::compares_with_a_string_literal(&f.body, &self.string_literal_names)
            });
        if compares_text
            && !imports.iter().any(|i: &ImportDecl| {
                i.path.len() == 2 && &*i.path[0] == "core" && &*i.path[1] == "c_str"
            })
        {
            imports.push(ImportDecl {
                path: vec!["core".into(), "c_str".into()],
            });
        }
        if give_main_its_root(&mut functions)
            && !imports.iter().any(|i: &ImportDecl| {
                i.path.len() == 2 && &*i.path[0] == "std" && &*i.path[1] == "root"
            })
        {
            imports.push(ImportDecl {
                path: vec!["std".into(), "root".into()],
            });
        }
        Ok(Program {
            module_path: self.source.to_string().into(), // Default fallback, should be overridden by pipeline
            file: None,
            package: None,
            standard_library: false,
            item_macros,
            imports,
            macros,
            externs,
            structs,
            enums,
            traits,
            impls,
            functions,
            consts,
            topologies,
            memories,
            transfer_impls,
            macro_call_sites: Vec::new(),
            macro_homes: Vec::new(),
            macro_written_at: Vec::new(),
            no_trusted_code: None,
        })
    }

    /// `impl Transfer<Memory::A, Memory::B> for Topology::X { fn ... }` — a transfer lowering
    /// (docs/custom_transfer_contract.md). The body is ordinary `fn` items, parsed by
    /// `parse_function` like an impl block's methods.
    ///
    /// The bodies are macro-expanded, structurally checked (E6015), and type-checked like impl
    /// methods -- a body that errors at top level errors identically inside a lowering. The
    /// `raw::` primitive obligations and the emitted code are the rest of the contract.
    ///
    /// The `for Topology::X` clause is required, because a lowering is code for one machine's
    /// edge. Two parts can declare the same edge and move it with different instructions
    /// (`cp.async` on Ampere, TMA on Hopper), and before Vx#353 only one of them could say so.
    pub(crate) fn parse_transfer_impl(&mut self) -> ParseResult<'a, TransferImplDecl> {
        let block_start = self.pos;
        let place_span = self.next_span();
        self.consume(&TokenType::Impl, "Expected 'impl'")?;
        // The old spelling, `impl transfer Memory::A -> Memory::B`, used the lowercase keyword.
        // It has no place to name a topology, which is the whole reason for the change, so it
        // gets a message pointing at the new form rather than a generic parse error.
        if self.check(&TokenType::Transfer) {
            return Err(self.error(
                "`impl transfer Memory::A -> Memory::B` is now \
                 `impl Transfer<Memory::A, Memory::B> for Topology::X`; a lowering is code for \
                 one machine's edge, so it has to name the machine",
            ));
        }
        let trait_name = self.expect_identifier("Expected 'Transfer' after 'impl'")?;
        if trait_name != "Transfer" {
            return Err(self.error(&format!(
                "Expected 'Transfer' after 'impl', got '{}'",
                trait_name
            )));
        }
        // `impl Transfer for SomeType` was the implicit-movement opt-in until Vx#353. It is
        // spelled `Relocatable` now, and it is a different question: whether a value may move
        // implicitly, not how bytes cross an edge.
        if self.check(&TokenType::For) {
            return Err(self.error(
                "`Transfer` names an edge lowering and takes two memory spaces \
                 (`impl Transfer<Memory::A, Memory::B> for Topology::X`). For a type that may \
                 move implicitly across a topology boundary, the trait is `Relocatable`",
            ));
        }
        self.consume(
            &TokenType::LeftAngle,
            "Expected '<' after 'Transfer' (`impl Transfer<Memory::A, Memory::B> for \
             Topology::X`)",
        )?;
        let from = self.parse_memory_space()?;
        self.consume(&TokenType::Comma, "Expected ',' in 'impl Transfer<A, B>'")?;
        let to = self.parse_memory_space()?;
        self.consume(
            &TokenType::RightAngle,
            "Expected '>' after 'impl Transfer<A, B>'",
        )?;
        self.consume(
            &TokenType::For,
            "Expected 'for Topology::X' after 'impl Transfer<A, B>': a lowering is code for one \
             machine's edge, so it has to name the machine",
        )?;
        let topology = self.parse_topology()?;
        self.consume(
            &TokenType::LeftBrace,
            "Expected '{' after 'impl Transfer' header",
        )?;
        let mut methods = Vec::new();
        while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
            let mut doc_comment: Option<String> = None;
            while let TokenType::DocComment(c) = &self.peek().kind {
                let text = c.to_string();
                if let Some(existing) = &mut doc_comment {
                    existing.push('\n');
                    existing.push_str(&text);
                } else {
                    doc_comment = Some(text);
                }
                self.advance();
            }
            if !self.at_fn_start() {
                return Err(self.error(&format!(
                    "Expected 'fn' inside 'impl Transfer' (a lowering is functions only), got {:?}",
                    self.peek().kind
                )));
            }
            let mut method = self.parse_function()?;
            method.doc_comment = doc_comment;
            methods.push(method);
        }
        self.consume(
            &TokenType::RightBrace,
            "Expected '}' to close 'impl Transfer'",
        )?;
        self.record(RecordedKind::ImplBlock, block_start);
        Ok(TransferImplDecl {
            place: crate::syntax::DeclPlace {
                file: None,
                span: place_span,
            },
            from,
            to,
            topology,
            methods,
            doc_comment: None,
        })
    }
}
/// The word that writes `level`, for a message.
fn level_word(level: Visibility) -> &'static str {
    match level {
        Visibility::Public => "pub",
        Visibility::Package => "pkg",
        Visibility::Private => "private",
    }
}

/// `fn main(root : Root) -> i32` gets the capabilities of the program, and
/// `fn main(root : Root, args : Vec<String>) -> i32` also gets the words of the command line.
/// Its body becomes the function `main_with_root`. A generated `main` passes it the `Root` and
/// the words from `std::root`. The generated `unsafe` blocks are not trusted code that a program
/// wrote, so `vxc --audit` leaves them out. Returns whether `main` takes a `Root`.
fn give_main_its_root(functions: &mut Vec<Function>) -> bool {
    let takes_a_root = |f: &Function| {
        f.name.as_ref() == "main" && matches!(&f.params[..], [(_, t)] | [(_, t), _] if is_a_root(t))
    };
    let Some(user) = functions.iter_mut().find(|f| takes_a_root(f)) else {
        return false;
    };
    user.name = "main_with_root".into();
    let span = user.span;
    let mut main = Parser::parse_fn_from_str(if user.params.len() == 1 {
        "fn main() -> i32 { return main_with_root(unsafe { root_of_the_program() }); }"
    } else {
        "fn main(argc : i32, argv : *mut *mut i8) -> i32 { \
         return main_with_root(unsafe { root_of_the_program() }, \
         unsafe { arguments_of_the_program(argc, argv) }); }"
    });
    main.span = span;
    let Some(Statement::Return(ReturnStmt {
        expr: Some(Expr::FunctionCall(call)),
        ..
    })) = main.body.first_mut()
    else {
        unreachable!("the generated `main` is one `return` of a call");
    };
    for arg in &mut call.args {
        let Expr::UnsafeBlock(block) = arg else {
            unreachable!("each argument of the generated call is an `unsafe` block");
        };
        block.generated = true;
    }
    functions.push(main);
    true
}

fn is_a_root(t: &Type) -> bool {
    matches!(t, Type::Struct(name, _) if name.as_ref() == "Root")
}

/// Whether `params` start with a `Root` and have more after it than one `Vec<String>`.
fn takes_a_root_and_more(params: &[(crate::symbol::Symbol, Type)]) -> bool {
    let is_the_command_line = |t: &Type| {
        matches!(t, Type::GenericInstance(base, args)
            if matches!(&**base, Type::Struct(v, _) if v.as_ref() == "Vec")
                && matches!(args.as_slice(), [Type::Struct(s, _)] if s.as_ref() == "String"))
    };
    match params {
        [(_, root), rest @ ..] if is_a_root(root) => match rest {
            [] => false,
            [(_, words)] => !is_the_command_line(words),
            _ => true,
        },
        _ => false,
    }
}

/// Whether `f` is a `main` with parameters and no `Root` first.
fn takes_parameters_without_a_root(f: &Function) -> bool {
    f.name.as_ref() == "main" && f.params.first().is_some_and(|(_, t)| !is_a_root(t))
}

/// Whether `f` is the `main` that `give_main_its_root` writes, which makes the `Root` of the
/// program.
pub(crate) fn makes_the_root(f: &Function) -> bool {
    let [Statement::Return(ReturnStmt {
        expr: Some(Expr::FunctionCall(call)),
        ..
    })] = f.body.as_slice()
    else {
        return false;
    };
    f.name.as_ref() == "main"
        && call.name.as_ref() == "main_with_root"
        && !call.args.is_empty()
        && (call.args.iter()).all(|a| matches!(a, Expr::UnsafeBlock(block) if block.generated))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;
    use rstest::rstest;

    #[rstest]
    #[case("fn main() -> Tensor<f32, [?, ?]> {}")]
    fn test_parse_empty_function(#[case] input: &str) {
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        assert_eq!(program.functions.len(), 1);
        assert_eq!(program.functions[0].name.as_ref(), "main");
    }

    /// A `main` that takes a `Root` can take one more parameter: the words of the command line.
    #[rstest]
    #[case("fn main(root : Root) -> i32 { return 0; }", true)]
    #[case("fn main(root : Root, args : Vec<String>) -> i32 { return 0; }", true)]
    #[case("fn main(root : Root, count : i32) -> i32 { return 0; }", false)]
    #[case("fn main(root : Root, args : Vec<i32>) -> i32 { return 0; }", false)]
    #[case(
        "fn main(root : Root, args : Vec<String>, n : i32) -> i32 { return 0; }",
        false
    )]
    fn main_takes_a_root_and_only_the_command_line(#[case] input: &str, #[case] parses: bool) {
        let tokens = Lexer::new(input).tokenize();
        assert_eq!(
            Parser::new(&tokens, input).parse().is_ok(),
            parses,
            "{input}"
        );
    }

    /// A `main` without a `Root` takes no parameters. A method named `main` can take any.
    #[rstest]
    #[case("fn main() -> i32 { return 0; }", true)]
    #[case("fn main(argc : i32) -> i32 { return 0; }", false)]
    #[case("fn main(argc : i32, argv : *mut *mut i8) -> i32 { return 0; }", false)]
    #[case("fn main(args : Vec<String>) -> i32 { return 0; }", false)]
    #[case("pub fn main(n : i32) -> i32 { return n; }", false)]
    #[case(
        "struct S {} impl S { fn main(self : &S, n : i32) -> i32 { return n; } }",
        true
    )]
    fn main_without_a_root_takes_no_parameters(#[case] input: &str, #[case] parses: bool) {
        let tokens = Lexer::new(input).tokenize();
        assert_eq!(
            Parser::new(&tokens, input).parse().is_ok(),
            parses,
            "{input}"
        );
    }

    #[test]
    fn transfer_impl_parses_and_is_carried() {
        // The wrapper from docs/custom_transfer_contract.md:
        // `impl Transfer<Memory::A, Memory::B> for Topology::X { fn ... }`. The body is ordinary
        // Vx -- that is the design's whole point -- so an ordinary function must parse inside it
        // unchanged.
        let input = r#"
/// Fills a distinct destination, so this is the copy shape.
impl Transfer<Memory::L2, Memory::SMEM> for Topology::Dev {
    /// One cooperative copy loop.
    fn move_tile(n: i32) -> i32 {
        let mut i = 0;
        loop {
            if i >= n { break; }
            i = i + 1;
        }
        return i;
    }
}
"#;
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        assert_eq!(program.transfer_impls.len(), 1);
        let t = &program.transfer_impls[0];
        assert_eq!(t.from, crate::syntax::MemorySpace::from_name("L2"));
        assert_eq!(t.to, crate::syntax::MemorySpace::from_name("SMEM"));
        // The machine the lowering is for, which is the half the header used to have no
        // room for. Without it the edge pair was the whole key, across the compilation.
        assert_eq!(t.topology.display_name(), "Dev");
        assert_eq!(t.methods.len(), 1);
        assert_eq!(t.methods[0].name.as_ref(), "move_tile");
        // Doc comments attach at both levels, mirroring impl blocks.
        assert!(t.doc_comment.as_deref().unwrap().contains("copy shape"));
        assert!(t.methods[0]
            .doc_comment
            .as_deref()
            .unwrap()
            .contains("cooperative copy"));
        // And it did NOT leak into the trait-impl list.
        assert!(program.impls.is_empty());
    }

    #[test]
    fn transfer_impl_does_not_shadow_trait_impls() {
        // The dispatch is one token of lookahead on a keyword; a plain impl block right next to a
        // transfer impl must still land in `impls`. This is the regression the lookahead could
        // cause and must not.
        let input = r#"
struct Pair { a: i32 }
impl Pair {
    fn get(x: i32) -> i32 { return x; }
}
impl Transfer<Memory::GPU_HBM, Memory::L2> for Topology::Dev {
    fn stage() -> i32 { return 0; }
}
"#;
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        assert_eq!(program.impls.len(), 1);
        assert_eq!(program.transfer_impls.len(), 1);
        assert_eq!(program.impls[0].methods[0].name.as_ref(), "get");
    }

    #[rstest]
    // One space, not an edge: the header names the movement, so it needs both ends.
    #[case("impl Transfer<Memory::L2> for Topology::Dev { fn f() -> i32 { return 0; } }")]
    // No `for` clause. A lowering is code for one machine's edge, so the machine is required
    // -- this is the case the whole change exists to make impossible to leave out.
    #[case("impl Transfer<Memory::A, Memory::B> { fn f() -> i32 { return 0; } }")]
    // A topology name, not a bare identifier, after `for`.
    #[case("impl Transfer<Memory::A, Memory::B> for Dev { fn f() -> i32 { return 0; } }")]
    // The header takes memory spaces, not bare identifiers.
    #[case("impl Transfer<L2, SMEM> for Topology::Dev { fn f() -> i32 { return 0; } }")]
    // A lowering is functions only; a stray declaration inside is an error, not skipped.
    #[case("impl Transfer<Memory::A, Memory::B> for Topology::Dev { let x = 1; }")]
    // Unclosed body reaches Eof rather than looping forever.
    #[case("impl Transfer<Memory::A, Memory::B> for Topology::Dev { fn f() -> i32 { return 0; }")]
    // The old spelling is refused rather than silently reinterpreted.
    #[case("impl transfer Memory::A -> Memory::B { fn f() -> i32 { return 0; } }")]
    fn transfer_impl_rejects_malformed_headers(#[case] input: &str) {
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        assert!(parser.parse().is_err(), "should reject: {input}");
    }

    #[test]
    fn transfer_impl_bodies_are_macro_expanded() {
        // Macro expansion walks functions and impl methods; a lowering body must expand too, or
        // a MacroCall node survives for every downstream pass to trip on (Vx#352 review finding).
        let input = r#"
macro_rules! one { () => { 1 } }
impl Transfer<Memory::L2, Memory::SMEM> for Topology::Dev {
    fn move_tile() -> i32 { return one!(); }
}
"#;
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        let mut program = parser.parse().unwrap();
        let macros = crate::parser::MacroTable::new(std::iter::once(&program));
        let defaults = crate::resolver::collect_trait_defaults(std::iter::once(&program));
        let expander = crate::parser::MacroExpander::new(&macros, &defaults);
        expander.expand_module(&mut program).unwrap();
        let body = format!("{:?}", program.transfer_impls[0].methods[0].body);
        assert!(
            !body.contains("MacroCall"),
            "macro call survived expansion inside a transfer lowering: {body}"
        );
    }

    #[test]
    fn transfer_impl_signature_clone_keeps_bodies() {
        // The reverse of what this test pinned until #353, and the reversal is the
        // point. `clone_signature` strips function bodies so the parallel pipeline can
        // share a light Program, and a lowering body used to go with them -- but a
        // lowering's body is now a fact the checker reads at every transfer site: it is
        // what the derived traffic count is counted FROM.
        //
        // Stripped, the count came back as a confident zero with nothing to indicate a
        // body had gone missing. A derived figure that silently reports nothing when its
        // input vanished is worse than no figure, so the weight argument loses: these are
        // copy loops, a few statements each.
        let input = r#"
impl Transfer<Memory::L2, Memory::SMEM> for Topology::Dev {
    fn move_tile(n: i32) -> i32 { return n; }
}
fn ordinary(n: i32) -> i32 { return n; }
"#;
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        let sig = program.clone_signature();
        assert_eq!(sig.transfer_impls.len(), 1);
        assert!(
            !sig.transfer_impls[0].methods[0].body.is_empty(),
            "a lowering body must survive the signature clone -- the traffic counter reads it"
        );
        // The exemption is scoped to lowerings: an ordinary function beside it is still
        // stripped, so the light-Program property the clone exists for is intact.
        let ordinary = sig
            .functions
            .iter()
            .find(|f| f.name.as_ref() == "ordinary")
            .expect("the ordinary function survives as a signature");
        assert!(
            ordinary.body.is_empty(),
            "ordinary function bodies are still stripped"
        );
    }

    #[test]
    fn test_parse_distributed_matmul() {
        let input = r#"
fn distributed_matmul(a: Ref<Tensor<f32, [?, ?]>, Memory::CPU_DRAM>, b: Ref<Tensor<f32, [?, ?]>, Memory::CPU_DRAM>) -> Verified<Tensor<f32, [?, ?]>> {
    spawn on(Topology::NPU[0]) {
        let local_a = transfer(a, Memory::NPU_HBM);
        let local_b = transfer(b, Memory::NPU_HBM);
        let result = custom_matmul(local_a, local_b);
        return transfer(result, Memory::CPU_DRAM);
    }
}
        "#;
        let mut lexer = Lexer::new(input);
        let tokens = lexer.tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        assert_eq!(program.functions.len(), 1);

        let func = &program.functions[0];
        assert_eq!(func.name.as_ref(), "distributed_matmul");
        assert_eq!(func.params.len(), 2);
        assert_eq!(func.params[0].0.as_ref(), "a");

        // Assert return type is Verified<Tensor<f32, [?, ?]>>
        assert_eq!(
            func.return_type,
            Type::Verified(Box::new(Type::Tensor(
                ElementType::F32,
                vec![Dim::Dyn(None), Dim::Dyn(None)],
                None
            )))
        );

        // Assert body has one statement (spawn on)
        assert_eq!(func.body.len(), 1);
        if let Statement::Return(ReturnStmt {
            expr:
                Some(Expr::SpawnOn(SpawnOnExpr {
                    top,
                    stmts,
                    ret: _,
                    span: _,
                    arrivals: _,
                    max_registers: _,
                    split: _,
                    region_index: _,
                })),
            span: _,
        }) = &func.body[0]
        {
            assert_eq!(
                *top,
                // A topology index is a compile-time dimension, stamped to its default type at
                // parse time (#240) rather than left untyped like a value-position literal.
                Topology::NPU(Box::new(Expr::Number(NumberExpr {
                    written: None,
                    value: "0".to_string().into(),
                    ty: Some(ElementType::I32),
                    span: Span::default()
                })))
            );
            assert_eq!(stmts.len(), 4);
        } else {
            panic!("Expected SpawnOn statement, got {:#?}", func.body[0]);
        }
    }

    #[test]
    fn test_parse_let_mut_with_type() {
        let input =
            "fn main() -> Tensor<f32, [?, ?]> { let mut x: Tensor<f32, [?, ?]> = Tensor<f32>([1, 2]); }";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        let func = &program.functions[0];
        if let Statement::LetDecl(LetDeclStmt {
            local: _,
            name,
            is_mut,
            ty_ann: ty,
            expr,
            span: _,
        }) = &func.body[0]
        {
            assert_eq!(name.as_ref(), "x");
            assert!(is_mut);
            assert_eq!(
                ty,
                &Some(Type::Tensor(
                    ElementType::F32,
                    vec![Dim::Dyn(None), Dim::Dyn(None)],
                    None
                ))
            );
            if let Expr::FunctionCall(FunctionCallExpr {
                owner_type_args: _,
                name: func_name,
                args,
                ..
            }) = expr
            {
                assert_eq!(func_name.as_ref(), "Tensor");
                assert_eq!(args.len(), 1);
                if let Expr::Array(ArrayExpr { elements, span: _ }) = &args[0] {
                    assert_eq!(elements.len(), 2);
                } else {
                    panic!("Expected array");
                }
            } else {
                panic!("Expected function call");
            }
        } else {
            panic!("Expected LetDecl");
        }
    }

    #[test]
    fn test_transfer_rejected_as_let_and_for_name() {
        // `transfer` used to parse as a binding and only fail later at a call site
        // (`Expected '(' after transfer`). let/for must refuse it like other keywords.
        let cases = [
            "fn main() -> i32 { let transfer = 3; return 0; }",
            "fn main() -> i32 { for transfer in 0..3 { } return 0; }",
        ];
        for input in cases {
            let tokens = crate::lexer::Lexer::new(input).tokenize();
            let mut parser = Parser::new(&tokens, input);
            let err = parser
                .parse_function()
                .expect_err("transfer as a binding name should fail");
            let msg = err.format(input, None);
            assert!(
                msg.contains("`transfer` is a keyword and cannot be used as a name"),
                "message was: {msg}"
            );
            assert!(
                !msg.contains("Expected '(' after transfer"),
                "must not fall through to the call-site error: {msg}"
            );
        }
        // Point at `transfer` itself for the let case (col 24), not at `=`.
        let let_input = cases[0];
        let tokens = crate::lexer::Lexer::new(let_input).tokenize();
        let mut parser = Parser::new(&tokens, let_input);
        let msg = parser.parse_function().unwrap_err().format(let_input, None);
        assert!(
            msg.contains("Error at 1:24:"),
            "expected span on transfer, got: {msg}"
        );
    }

    #[test]
    fn test_keyword_rejected_as_for_and_fn_name() {
        // FileCheck on parser_keyword_as_name.vx stops at the first error (let);
        // these keep for/fn coverage in the unit suite.
        let for_input = "fn main() -> i32 { for across in 0..3 { } return 0; }";
        let tokens = crate::lexer::Lexer::new(for_input).tokenize();
        let mut parser = Parser::new(&tokens, for_input);
        let msg = parser
            .parse_function()
            .expect_err("for across should fail")
            .format(for_input, None);
        assert!(
            msg.contains("`across` is a keyword and cannot be used as a name"),
            "message was: {msg}"
        );

        let fn_input = "fn across() -> i32 { return 0; }";
        let tokens = crate::lexer::Lexer::new(fn_input).tokenize();
        let mut parser = Parser::new(&tokens, fn_input);
        let msg = parser
            .parse_function()
            .expect_err("fn across should fail")
            .format(fn_input, None);
        assert!(
            msg.contains("`across` is a keyword and cannot be used as a name"),
            "message was: {msg}"
        );
        assert!(
            msg.contains("Error at 1:4:"),
            "expected span on across, got: {msg}"
        );
    }

    #[test]
    fn test_self_parameter_needs_a_type() {
        // A bare `self` in an impl method is a Rust habit. Suggest `Self`.
        let input = "impl P { fn get(self) -> i64 { return self.a; } }";
        let tokens = crate::lexer::Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let msg = parser
            .parse_impl_block()
            .expect_err("bare self should fail")
            .format(input, None);
        assert!(
            msg.contains(
                "`self` needs a type. Write `self : &Self`, `self : &mut Self` or `self : Self`."
            ),
            "message was: {msg}"
        );
        assert!(
            !msg.contains("Expected ':'"),
            "must not fall through to the generic colon error: {msg}"
        );
    }

    #[test]
    fn test_self_parameter_needs_a_type_in_a_trait() {
        // A trait method uses the same param parser and has no impl_self. The message
        // must still name `Self`, not a placeholder like `T`.
        let input = "trait Get { fn get(self) -> i64; }";
        let tokens = crate::lexer::Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let msg = parser
            .parse_trait_decl()
            .expect_err("bare self in a trait should fail")
            .format(input, None);
        assert!(
            msg.contains(
                "`self` needs a type. Write `self : &Self`, `self : &mut Self` or `self : Self`."
            ),
            "message was: {msg}"
        );
        assert!(
            !msg.contains("`self : &T`") && !msg.contains("`self : T`"),
            "must not suggest a placeholder T: {msg}"
        );
    }

    #[test]
    fn test_parse_for_loop() {
        let input = "fn main() -> Tensor<f32, [?, ?]> { for i in 0..10 { x = 5; } }";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        if let Statement::ForLoop(ForLoopStmt {
            local: _,
            iter,
            iterable,
            body,
            invariants: _,
            span: _,
            next_fn: _,
            unroll: _,
            across: None,
        }) = &program.functions[0].body[0]
        {
            assert_eq!(iter, "i");
            if let Expr::Range(RangeExpr {
                start,
                end,
                span: _,
            }) = &**iterable
            {
                assert_eq!(
                    **start,
                    Expr::Number(NumberExpr {
                        written: None,
                        value: "0".to_string().into(),
                        ty: None,
                        span: Span::default()
                    })
                );
                assert_eq!(
                    **end,
                    Expr::Number(NumberExpr {
                        written: None,
                        value: "10".to_string().into(),
                        ty: None,
                        span: Span::default()
                    })
                );
            } else {
                panic!("Expected Range expression for iterable");
            }
            assert_eq!(body.len(), 1);
            if let Statement::Assign(AssignStmt { lhs, rhs, .. }) = &body[0] {
                if let Expr::Identifier(id) = lhs {
                    assert_eq!(id.name.as_ref(), "x");
                } else {
                    panic!("Expected Identifier");
                }
                if let Expr::Number(num) = rhs {
                    assert_eq!(num.value.as_ref(), "5");
                    assert_eq!(num.ty, None);
                } else {
                    panic!("Expected Number");
                }
            } else {
                panic!("Expected Assign");
            }
        } else {
            panic!("Expected ForLoop");
        }
    }

    #[test]
    fn test_parse_compound_assign() {
        let input = "fn main() -> Tensor<f32, [?, ?]> { x[0] += y * z; }";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        if let Statement::CompoundAssign(CompoundAssignStmt { lhs, op, rhs, .. }) =
            &program.functions[0].body[0]
        {
            assert_eq!(*op, BinaryOp::Add);
            if let Expr::IndexAccess(IndexAccessExpr {
                base: arr,
                index: idx,
                span: _,
            }) = lhs
            {
                if let Expr::Identifier(id) = &**arr {
                    assert_eq!(id.name.as_ref(), "x");
                } else {
                    panic!("Expected Identifier");
                }
                if let Expr::Number(num) = &**idx {
                    assert_eq!(num.value.as_ref(), "0");
                    // Unsuffixed literals parse untyped and are inferred at type-check (#240).
                    assert_eq!(num.ty, None);
                } else {
                    panic!("Expected Number");
                }
            } else {
                panic!("Expected IndexAccess");
            }

            if let Expr::BinaryOp(BinaryOpExpr {
                lhs: left,
                op: binop,
                rhs: right,
                ..
            }) = rhs
            {
                assert_eq!(*binop, BinaryOp::Mul);
                if let Expr::Identifier(id) = &**left {
                    assert_eq!(id.name.as_ref(), "y");
                } else {
                    panic!("Expected Identifier");
                }
                if let Expr::Identifier(id) = &**right {
                    assert_eq!(id.name.as_ref(), "z");
                } else {
                    panic!("Expected Identifier");
                }
            } else {
                panic!("Expected BinaryOp");
            }
        } else {
            panic!("Expected CompoundAssign");
        }
    }

    #[test]
    fn test_parse_member_and_method() {
        let input = "fn main() -> Tensor<f32, [?, ?]> { x.shape.scaled(Memory::NPU_HBM); }";
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        if let Statement::ExprStmt(ExprStmtStmt {
            expr,
            has_semi: _,
            span: _,
        }) = &program.functions[0].body[0]
        {
            if let Expr::MethodCall(MethodCallExpr {
                base: obj,
                method_name: method,
                args,
                span: _,
                type_args: _,
            }) = expr
            {
                assert_eq!(method.as_ref(), "scaled");
                assert_eq!(args.len(), 1);
                if let Expr::MemberAccess(MemberAccessExpr {
                    base: inner_obj,
                    member,
                    struct_ty: _,
                    span: _,
                }) = &**obj
                {
                    assert_eq!(member.as_ref(), "shape");
                    if let Expr::Identifier(id) = &**inner_obj {
                        assert_eq!(id.name.as_ref(), "x");
                    } else {
                        panic!("Expected Identifier");
                    }
                } else {
                    panic!("Expected MemberAccess");
                }
            } else {
                panic!("Expected MethodCall");
            }
        } else {
            panic!("Expected ExprStmt");
        }
    }

    #[test]
    fn test_parse_full_custom_matmul() {
        let input = r#"
        fn custom_matmul(a: Ref<Tensor<f32, [?, ?]>, Memory::NPU_HBM>, b: Ref<Tensor<f32, [?, ?]>, Memory::NPU_HBM>) -> Verified<Tensor<f32, [?, ?]>> {
            spawn on(Topology::NPU[0]) {
                let mut result: Tensor<f32, [?, ?]> = Tensor<f32, [?, ?], Memory::NPU_HBM>::uninit([a.shape[0], b.shape[1]]);
                for i in 0..a.shape[0] {
                    for j in 0..b.shape[1] {
                        result[i][j] = 0;
                        for k in 0..a.shape[1] {
                            result[i][j] += a[i][k] * b[k][j];
                        }
                    }
                }
                return Verified(result);
            }
        }
        "#;
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();
        assert_eq!(program.functions.len(), 1);
        let func = &program.functions[0];
        assert_eq!(func.name.as_ref(), "custom_matmul");
        if let Statement::Return(ReturnStmt {
            expr:
                Some(Expr::SpawnOn(SpawnOnExpr {
                    top: _,
                    stmts,
                    ret: _,
                    span: _,
                    arrivals: _,
                    max_registers: _,
                    split: _,
                    region_index: _,
                })),
            span: _,
        }) = &func.body[0]
        {
            assert_eq!(stmts.len(), 3); // Let, For, Return
        } else {
            panic!("Expected SpawnOn, got {:#?}", func.body[0]);
        }
    }

    #[test]
    fn test_parse_struct_and_pointers() {
        let input = r#"
        struct Config {
            value: Tensor<i32, [?, ?]>,
            threshold: Tensor<f32, [?, ?]>
        }

        fn update_config(c: &mut Config) -> bool {
            unsafe {
                let ptr: *mut Config = &mut c;
                *ptr = Config { value: 10, threshold: 0.5 };
            }
            return c.value < 20;
        }
        "#;
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();

        assert_eq!(program.structs.len(), 1);
        assert_eq!(program.structs[0].name.as_ref(), "Config");
        assert_eq!(program.structs[0].fields.len(), 2);
        assert_eq!(program.structs[0].fields[0].0.as_ref(), "value");

        assert_eq!(program.functions.len(), 1);
        let func = &program.functions[0];
        assert_eq!(func.name.as_ref(), "update_config");

        // Param should be &mut Config
        let param_ty = &func.params[0].1;
        if let Type::Borrow {
            inner,
            mem_space: None,
            is_mut: true,
            ..
        } = param_ty
        {
            if let Type::Struct(s, _) = &**inner {
                assert_eq!(s.as_ref(), "Config");
            } else {
                panic!("Expected Struct");
            }
        } else {
            panic!("Expected Borrow");
        }

        // Body should have unsafe block
        if let Statement::ExprStmt(ExprStmtStmt {
            expr:
                Expr::UnsafeBlock(UnsafeBlockExpr {
                    stmts, ret: None, ..
                }),
            has_semi: _,
            span: _,
        }) = &func.body[0]
        {
            assert_eq!(stmts.len(), 2);
        } else {
            panic!("Expected UnsafeBlock");
        }
    }

    #[test]
    fn test_parse_extern() {
        let input = r#"
        extern "C" {
            fn malloc(size: Tensor<i32, [?, ?]>) -> *mut Tensor<f32, [?, ?]>;
        }
        "#;
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();

        assert_eq!(program.externs.len(), 1);
        assert_eq!(program.externs[0].name.as_ref(), "malloc");
        assert_eq!(program.externs[0].params.len(), 1);
        if let Type::Pointer(inner, None, true) = &program.externs[0].return_type {
            assert_eq!(
                **inner,
                Type::Tensor(ElementType::F32, vec![Dim::Dyn(None), Dim::Dyn(None)], None)
            );
        } else {
            panic!("Expected pointer return type");
        }
    }

    #[test]
    fn test_parse_implicit_return() {
        let input = r#"
fn stdout_write(buffer: *const u8, len: i64) -> i64 {
    vx_stdout_write(buffer, len)
}

fn stderr_write(buffer: *const u8, len: i64) -> i64 {
    vx_stderr_write(buffer, len);
}
        "#;
        let tokens = Lexer::new(input).tokenize();
        let mut parser = Parser::new(&tokens, input);
        let program = parser.parse().unwrap();

        assert_eq!(program.functions.len(), 2);

        // stdout_write should have a Return statement (implicit return converted)
        let func1 = &program.functions[0];
        if let Statement::Return(ReturnStmt { expr, span: _ }) = &func1.body[0] {
            if let Some(Expr::FunctionCall(FunctionCallExpr {
                owner_type_args: _,
                name,
                args,
                ..
            })) = expr
            {
                assert_eq!(name.as_ref(), "vx_stdout_write");
                assert_eq!(args.len(), 2);
            } else {
                panic!("Expected FunctionCall in implicit return");
            }
        } else {
            panic!("Expected Return statement from implicit return");
        }

        // stderr_write should have an ExprStmt with has_semicolon = true
        let func2 = &program.functions[1];
        if let Statement::ExprStmt(ExprStmtStmt {
            expr,
            has_semi: has_semicolon,
            span: _,
        }) = &func2.body[0]
        {
            assert!(*has_semicolon);
            if let Expr::FunctionCall(FunctionCallExpr {
                owner_type_args: _,
                name,
                args,
                ..
            }) = expr
            {
                assert_eq!(name.as_ref(), "vx_stderr_write");
                assert_eq!(args.len(), 2);
            } else {
                panic!("Expected FunctionCall in ExprStmt");
            }
        } else {
            panic!("Expected ExprStmt with semicolon");
        }
    }

    /// The level of a field to read and to change. `get`, `set` and `pkg` can still name a
    /// field. `Err` holds a part of the error for a field that the parser refuses.
    #[rstest]
    #[case("x : u64", Ok(("x", Visibility::Private, Visibility::Private)))]
    #[case("pub x : u64", Ok(("x", Visibility::Public, Visibility::Public)))]
    #[case("pkg x : u64", Ok(("x", Visibility::Package, Visibility::Package)))]
    #[case("pub get x : u64", Ok(("x", Visibility::Public, Visibility::Private)))]
    #[case("pkg get x : u64", Ok(("x", Visibility::Package, Visibility::Private)))]
    #[case("pub get pkg set x : u64", Ok(("x", Visibility::Public, Visibility::Package)))]
    #[case("pub get : u64", Ok(("get", Visibility::Public, Visibility::Public)))]
    #[case("pkg : u64", Ok(("pkg", Visibility::Private, Visibility::Private)))]
    #[case("set : u64", Ok(("set", Visibility::Private, Visibility::Private)))]
    #[case("pub get pub set x : u64", Err("is the same as `pub`"))]
    #[case(
        "pkg get pub set x : u64",
        Err("cannot be higher than the level to read it")
    )]
    #[case("get x : u64", Err("`get` comes after a level"))]
    #[case("ws x : u64", Err("needs a workspace group"))]
    fn a_field_has_a_level_to_read_and_one_to_change(
        #[case] field: &str,
        #[case] expected: Result<(&str, Visibility, Visibility), &str>,
    ) {
        let input = format!("struct S {{ {field} }}");
        let tokens = Lexer::new(&input).tokenize();
        let parsed = Parser::new(&tokens, &input).parse();
        let (name, read, write) = match expected {
            Ok(level) => level,
            Err(part) => {
                let error = format!("{:?}", parsed.expect_err(&input));
                assert!(error.contains(part), "{input}: {error}");
                return;
            }
        };
        let program = parsed.unwrap_or_else(|e| panic!("{input}: {e:?}"));
        let s = &program.structs[0];
        assert_eq!(s.fields[0].0.as_ref(), name, "{input}");
        let level = crate::syntax::decl::FieldLevel { read, write };
        assert_eq!(s.field_levels, vec![level], "{input}");
    }

    /// `sealed` before `trait`. It needs `pub`, and it can still name a variable. `Err` holds a
    /// part of the error for a program that the parser refuses.
    #[rstest]
    #[case("pub sealed trait T { fn f(self : &Self) -> i64; }", Ok(true))]
    #[case("pub { sealed trait T { fn f(self : &Self) -> i64; } }", Ok(true))]
    #[case("pub trait T { fn f(self : &Self) -> i64; }", Ok(false))]
    #[case(
        "pub trait T { fn f(self : &Self) -> i64; } fn g() -> i64 { let sealed = 1; return sealed; }",
        Ok(false)
    )]
    #[case(
        "pkg sealed trait T { fn f(self : &Self) -> i64; }",
        Err("`sealed` needs `pub`")
    )]
    #[case(
        "sealed trait T { fn f(self : &Self) -> i64; }",
        Err("`sealed` needs `pub`")
    )]
    #[case(
        "sealed pub trait T { fn f(self : &Self) -> i64; }",
        Err("write `pub sealed trait`")
    )]
    #[case(
        "sealed pkg trait T { fn f(self : &Self) -> i64; }",
        Err("write `pub sealed trait`")
    )]
    #[case(
        "sealed ws trait T { fn f(self : &Self) -> i64; }",
        Err("write `pub sealed trait`")
    )]
    fn a_sealed_trait_is_pub(#[case] input: &str, #[case] expected: Result<bool, &str>) {
        let tokens = Lexer::new(input).tokenize();
        let parsed = Parser::new(&tokens, input).parse();
        match expected {
            Ok(sealed) => {
                let program = parsed.unwrap_or_else(|e| panic!("{input}: {e:?}"));
                assert_eq!(program.traits[0].sealed, sealed, "{input}");
                assert_eq!(program.traits[0].visibility, Visibility::Public, "{input}");
            }
            Err(part) => {
                let error = format!("{:?}", parsed.expect_err(input));
                assert!(error.contains(part), "{input}: {error}");
            }
        }
    }

    /// The level of the impl in each `head` that the parser takes, or a part of its error.
    /// An impl with no level has the level of its trait, which `Public` stands for.
    #[rstest]
    #[case("impl Show for P", Ok(Visibility::Public))]
    #[case("pkg impl Show for P", Ok(Visibility::Package))]
    #[case("pkg unsafe impl Show for P", Ok(Visibility::Package))]
    #[case("pkg extern impl Show for P", Ok(Visibility::Package))]
    #[case("pkg unsafe extern impl Show for P", Ok(Visibility::Package))]
    #[case("pub impl Show for P", Err("so it takes no `pub`"))]
    #[case("ws impl Show for P", Err("Write `pkg impl`"))]
    #[case("pkg impl P", Err("an inherent impl takes no level"))]
    #[case("pub impl P", Err("as in `pub fn`"))]
    #[case("pkg impl Drop for P", Err("the compiler uses an impl of `Drop`"))]
    #[case(
        "pkg impl Iterator for P",
        Err("the compiler uses an impl of `Iterator`")
    )]
    #[case(
        "pkg impl Transfer<Memory::A, Memory::B> for Topology::X",
        Err("takes no level")
    )]
    #[case("pkg { pkg impl Show for P", Err("block can hold only"))]
    fn an_impl_can_be_pkg(#[case] head: &str, #[case] expected: Result<Visibility, &str>) {
        let close = if head.starts_with("pkg {") { "}" } else { "" };
        let input = format!("{head} {{ }} {close}");
        let tokens = Lexer::new(&input).tokenize();
        let parsed = Parser::new(&tokens, &input).parse();
        match expected {
            Ok(level) => {
                let program = parsed.unwrap_or_else(|e| panic!("{input}: {e:?}"));
                assert_eq!(program.impls[0].visibility, level, "{input}");
            }
            Err(part) => {
                let error = format!("{:?}", parsed.expect_err(&input));
                assert!(error.contains(part), "{input}: {error}");
            }
        }
    }
    #[test]
    fn elements_attribute_names_the_pointer_and_length_fields() {
        let input =
            "#[elements(data, len)] pub struct Buf<T> { data : *mut T, len : i32, cap : i32 }";
        let tokens = Lexer::new(input).tokenize();
        let program = Parser::new(&tokens, input)
            .parse()
            .unwrap_or_else(|e| panic!("{input}: {}", e.format(input, None)));
        assert_eq!(
            program.structs[0].elements,
            Some(crate::syntax::StructElements {
                data: "data".into(),
                len: "len".into(),
            })
        );
    }

    #[rstest]
    #[case(
        "#[elements(data, len)] struct B { data : *mut i32, len : i32, cap : i32 }",
        Ok(())
    )]
    #[case(
        "#[elements(ptr, count)] struct B { ptr : *mut i32, count : i32 }",
        Ok(())
    )]
    #[case(
        "#[elements(ptr, len)] struct B { len : i32 }",
        Err("has no field `ptr`")
    )]
    #[case(
        "#[elements(data, len)] struct B { data : *mut i32 }",
        Err("has no field `len`")
    )]
    #[case(
        "#[elements(data, data)] struct B { data : *mut i32 }",
        Err("names one field twice")
    )]
    #[case(
        "#[elements(data, len)] struct B { data : *mut i32, len : i32, elements : i32 }",
        Err("cannot have a field named `elements`")
    )]
    #[case(
        "#[elements(data, len)] fn f() -> i32 { return 0; }",
        Err("applies only to a struct")
    )]
    #[case(
        "#[elements(data, len)] #[elements(data, len)] struct B { data : *mut i32, len : i32 }",
        Err("one `#[elements(data, len)]` attribute")
    )]
    #[case(
        "#[elements(data, len, extra)] struct B { data : *mut i32, len : i32 }",
        Err("Expected ')'")
    )]
    fn an_elements_attribute_has_two_distinct_fields(
        #[case] input: &str,
        #[case] expected: Result<(), &str>,
    ) {
        let tokens = Lexer::new(input).tokenize();
        let parsed = Parser::new(&tokens, input).parse();
        match expected {
            Ok(()) => {
                assert!(parsed.is_ok(), "{input}: {parsed:?}");
            }
            Err(part) => {
                let error = parsed.expect_err(input).format(input, None);
                assert!(error.contains(part), "{input}: {error}");
            }
        }
    }
}
