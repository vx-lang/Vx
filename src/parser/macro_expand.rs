//===- macro_expand.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// AST transformations for expanding macros into inline code during compilation.
//
// This lives under parser/ rather than syntax/ because expanding a macro means parsing the
// tokens it produced back into AST, so the expander needs the parser.
//
//===----------------------------------------------------------------------===//

use crate::lexer::OwnedTokenType;
use crate::symbol::Symbol;
use crate::syntax::*;
use crate::syntax::{Delimiter, Span};
use std::collections::HashMap;

/// The macros that `expand_macro_call` expands itself, with no `macro_rules!`.
pub const BUILT_IN_MACROS: [&str; 8] = [
    "mlir",
    "vec",
    "print",
    "eprint",
    "println",
    "eprintln",
    "print_s",
    "println_s",
];

/// The most macro calls that can nest, each in the code that the call before it wrote. Rust has
/// the same limit. A macro that calls itself with no end reaches it.
const MAX_MACRO_DEPTH: usize = 128;

/// The most tokens that the macro calls of one file can write in all. A macro that writes two
/// calls of itself doubles its code at each level, and reaches this limit.
const MAX_MACRO_TOKENS: usize = 1_000_000;

/// What a call of a macro expands to.
enum MacroBody {
    /// A body that is one expression.
    Expr(Box<expr::Expr>),
    /// Any other body. Only a call that is a statement of its own can expand to statements.
    Stmts(Vec<stmt::Statement>),
}

/// The `macro_rules` of a program. A module can call the macros that it defines and the macros
/// of the modules that it imports. So the expansion of a module depends only on its imports.
#[derive(Debug, Default)]
pub struct MacroTable {
    /// The rules of each macro, by module path and then by macro name. A name defined twice in
    /// one module has two entries.
    defined: HashMap<Symbol, HashMap<Symbol, Vec<Vec<MacroRule>>>>,
    /// The modules that each module imports, by module path.
    imports: HashMap<Symbol, Vec<Symbol>>,
    /// The file name of each module, for a message.
    files: HashMap<Symbol, String>,
}

impl MacroTable {
    pub fn new<'p>(modules: impl IntoIterator<Item = &'p VxModule>) -> Self {
        let mut table = Self::default();
        for m in modules {
            let defined = table.defined.entry(m.module_path.clone()).or_default();
            for mac in &m.macros {
                defined
                    .entry(mac.name.clone())
                    .or_default()
                    .push(mac.rules.clone());
            }
            let mut imports: Vec<Symbol> = Vec::new();
            for import in &m.imports {
                let path: Vec<&str> = import.path.iter().map(|s| s.as_ref()).collect();
                let name = Symbol::from(path.join("::").as_str());
                if name != m.module_path && !imports.contains(&name) {
                    imports.push(name);
                }
            }
            table.imports.insert(m.module_path.clone(), imports);
            let file = m.file.as_deref().unwrap_or(m.module_path.as_ref());
            let file = std::path::Path::new(file)
                .file_name()
                .map_or(file.to_string(), |n| n.to_string_lossy().into_owned());
            table.files.insert(m.module_path.clone(), file);
        }
        table
    }

    fn file<'s>(&'s self, module: &'s Symbol) -> &'s str {
        self.files
            .get(module)
            .map_or(module.as_ref(), |f| f.as_str())
    }

    /// The rules of the macro `name` that `module` can call: one in the module itself or in a
    /// module that it imports. More than one is an error, as is none.
    fn rules<'s>(
        &'s self,
        module: &'s Symbol,
        name: &str,
    ) -> Result<(&'s Symbol, &'s [MacroRule]), String> {
        let visible = std::iter::once(module).chain(self.imports.get(module).into_iter().flatten());
        let mut found: Vec<(&Symbol, &[MacroRule])> = Vec::new();
        for m in visible {
            for rules in self
                .defined
                .get(m)
                .and_then(|d| d.get(name))
                .into_iter()
                .flatten()
            {
                found.push((m, rules.as_slice()));
            }
        }
        match found.as_slice() {
            [(home, rules)] => Ok((*home, *rules)),
            [] => {
                let mut elsewhere: Vec<&Symbol> = self
                    .defined
                    .iter()
                    .filter(|(m, d)| *m != module && d.contains_key(name))
                    .map(|(m, _)| m)
                    .collect();
                elsewhere.sort();
                let Some(m) = elsewhere.first() else {
                    return Err(format!("Macro {name} not found"));
                };
                // A root file has its path as its module path, and no import can name it.
                let import = match m.contains('/') || m.ends_with(".vx") {
                    true => String::new(),
                    false => format!(" Add `import {m};`."),
                };
                Err(format!(
                    "Macro {name} not found. `{}` defines it, and `{}` does not import \
                     `{}`.{import}",
                    self.file(m),
                    self.file(module),
                    self.file(m),
                ))
            }
            _ => {
                let mut files: Vec<&str> = found.iter().map(|(m, _)| self.file(m)).collect();
                files.sort();
                files.dedup();
                let places = match files.as_slice() {
                    [one] => format!("`{one}` defines it {} times", found.len()),
                    [rest @ .., last] => format!(
                        "it is in {} and `{last}`",
                        rest.iter()
                            .map(|f| format!("`{f}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                    [] => unreachable!("a macro that is found is in a file"),
                };
                Err(format!(
                    "`{}` can call more than one macro `{name}`: {places}. Give each macro its \
                     own name.",
                    self.file(module)
                ))
            }
        }
    }
}

pub struct MacroExpander<'a> {
    pub macros: &'a MacroTable,
    /// The module that this expander expands. Its macros and those of its imports are the
    /// macros that it can call.
    module: Symbol,
    /// For each expansion, by its id less 1: where to report the code that it wrote. See
    /// `Program::macro_call_sites`.
    call_sites: std::cell::RefCell<Vec<Option<Span>>>,
    /// For each expansion, by its id less 1: the module whose privileges its tokens have. See
    /// `Program::macro_homes`.
    homes: std::cell::RefCell<Vec<Option<Symbol>>>,
    /// For each expansion, by its id less 1: a place in the file of the module that wrote its
    /// tokens. See `Program::macro_written_at`.
    written_at: std::cell::RefCell<Vec<Option<Span>>>,
    /// The trait methods that carry a default body, across every module. Held here because
    /// filling them in is the last thing expansion does, and it has to be the last thing:
    /// an impl a macro produced is entitled to the defaults, and nothing before expansion
    /// can see it.
    pub trait_defaults: &'a crate::resolver::TraitDefaults,
    /// The id the last expansion in this module got. Counted per module, so a parallel compile
    /// gives the same ids as a normal one.
    expansions: std::cell::Cell<u32>,
    /// The variables in scope at the macro call that is being expanded. The parsers of the
    /// expansion read `a < b` after one of them as a comparison.
    call_locals: std::cell::RefCell<Vec<Symbol>>,
    /// The number of macro calls around the code that this expander now expands.
    depth: std::cell::Cell<usize>,
    /// The tokens that the macro calls of this module wrote so far.
    tokens_written: std::cell::Cell<usize>,
}

fn take_expr(expr: &mut expr::Expr) -> expr::Expr {
    std::mem::replace(
        expr,
        expr::Expr::Number(expr::NumberExpr::new(
            "0".into(),
            None,
            crate::syntax::Span::default(),
        )),
    )
}
/// Split a `print!`/`println!` format string at its `{}` placeholders and interleave the
/// arguments, so `println!("a={} b={}", x, y)` becomes the four pieces `"a="`, `x`, `" b="`, `y`.
///
/// Both lowering paths print a macro's arguments in sequence, so doing this here is the whole
/// implementation of formatting -- and it fixes both paths at once. Without it the format string
/// was printed verbatim, placeholders included, and the arguments were appended after it:
/// `println!("value={}", x)` wrote `value={}1.5`.
///
/// `{{` and `}}` are the escapes for a literal brace, as in Rust. `{:.N}` prints a float with `N`
/// decimals: the second list gives `Some(N)` for its piece, and it is empty when no piece has
/// one. Any other format spec (`{:5}`, `{name}`) is refused rather than silently printed, so the
/// gap is visible where it is written.
///
/// A leading string with no `{}` at all is left alone: it is a label, and `println!("count: ", v)`
/// -- print the arguments in sequence -- is how the corpus already spells that.
fn interleave_format_args(
    exprs: Vec<expr::Expr>,
    macro_name: &str,
) -> Result<(Vec<expr::Expr>, Vec<Option<u8>>), String> {
    // Only a leading string literal is a format string. `print!(x)` prints a value and has none.
    let Some(expr::Expr::StringLiteral(fmt)) = exprs.first() else {
        return Ok((exprs, Vec::new()));
    };
    let (text, fmt_span) = (fmt.value.as_ref().to_string(), fmt.span);
    let mut pieces: Vec<expr::Expr> = Vec::new();
    let mut precisions: Vec<Option<u8>> = Vec::new();
    let mut lit = String::new();
    let mut args = exprs.iter().skip(1);
    let mut used = 0usize;
    let mut chars = text.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                lit.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                lit.push('}');
            }
            '{' => {
                let mut precision = None;
                if chars.peek() == Some(&':') {
                    // `{:.N}`: a float with `N` decimals, as in Rust.
                    chars.next();
                    let mut digits = String::new();
                    if chars.next() == Some('.') {
                        while let Some(d) = chars.peek().copied().filter(char::is_ascii_digit) {
                            digits.push(d);
                            chars.next();
                        }
                    }
                    match digits.parse::<u8>() {
                        Ok(n) if chars.peek() == Some(&'}') => precision = Some(n),
                        _ => {
                            return Err(format!(
                                "{macro_name}: a format spec can only be `{{:.N}}`, the decimals of a float, with N from 0 to 255; write other values as arguments of their own"
                            ))
                        }
                    }
                }
                if chars.peek() != Some(&'}') {
                    return Err(format!(
                        "{macro_name}: only `{{}}` and `{{:.N}}` are supported in a format string; write the value as its own argument"
                    ));
                }
                chars.next();
                let Some(arg) = args.next() else {
                    return Err(format!(
                        "{macro_name}: the format string has more `{{}}` than arguments"
                    ));
                };
                used += 1;
                if !lit.is_empty() {
                    pieces.push(expr::Expr::StringLiteral(expr::StringLiteralExpr::new(
                        std::mem::take(&mut lit),
                        fmt_span,
                    )));
                    precisions.push(None);
                }
                pieces.push(arg.clone());
                precisions.push(precision);
            }
            '}' => return Err(format!("{macro_name}: unmatched `}}` in the format string")),
            _ => lit.push(c),
        }
    }
    if !lit.is_empty() {
        pieces.push(expr::Expr::StringLiteral(expr::StringLiteralExpr::new(
            lit, fmt_span,
        )));
        precisions.push(None);
    }
    if precisions.iter().all(Option::is_none) {
        precisions.clear();
    }
    let supplied = exprs.len() - 1;
    // A leading string with no placeholders is a label, not a format string: Vx prints a macro's
    // arguments in sequence, and `println!("count: ", v)` is the established spelling for that.
    // Only a string that uses `{}` is held to matching its arguments.
    if used == 0 {
        // No placeholders: a label, printed with the arguments after it. Rebuild only when the
        // escape pass actually changed the text, so `{{` still reaches the output as `{`.
        let unescaped = match pieces.first() {
            Some(expr::Expr::StringLiteral(p)) => p.value.as_ref() != text,
            _ => false,
        };
        if unescaped {
            let mut out = pieces;
            out.extend(exprs.iter().skip(1).cloned());
            return Ok((out, Vec::new()));
        }
        return Ok((exprs, Vec::new()));
    }
    if used != supplied {
        return Err(format!(
            "{macro_name}: the format string has {used} `{{}}` but {supplied} argument(s) were given"
        ));
    }
    Ok((pieces, precisions))
}

impl<'a> MacroExpander<'a> {
    pub fn new(macros: &'a MacroTable, trait_defaults: &'a crate::resolver::TraitDefaults) -> Self {
        Self {
            macros,
            module: Symbol::from(""),
            call_sites: std::cell::RefCell::new(Vec::new()),
            homes: std::cell::RefCell::new(Vec::new()),
            written_at: std::cell::RefCell::new(Vec::new()),
            trait_defaults,
            expansions: std::cell::Cell::new(0),
            call_locals: std::cell::RefCell::new(Vec::new()),
            depth: std::cell::Cell::new(0),
            tokens_written: std::cell::Cell::new(0),
        }
    }

    /// Go one level deeper in nested macro calls, for a call of `name`. An error past the limit.
    fn enter_macro_call(&self, name: &str) -> Result<(), String> {
        let depth = self.depth.get() + 1;
        if depth > MAX_MACRO_DEPTH {
            return Err(format!(
                "Error[{code}] in {file}: a call of macro `{name}` is inside \
                 {MAX_MACRO_DEPTH} other macro calls, and {MAX_MACRO_DEPTH} is the limit. \
                 Usually a macro calls itself, and no rule of the macro ends the calls.",
                code = crate::diagnostic::DiagnosticCode::E1014,
                file = self.macros.file(&self.module),
            ));
        }
        self.depth.set(depth);
        Ok(())
    }

    /// Count the `count` tokens that a call of macro `name` wrote. An error past the limit for
    /// one file.
    fn count_tokens_written(&self, name: &str, count: usize) -> Result<(), String> {
        let total = self.tokens_written.get() + count;
        if total > MAX_MACRO_TOKENS {
            return Err(format!(
                "Error[{code}] in {file}: the macro calls in this file wrote more than \
                 {MAX_MACRO_TOKENS} tokens, and that is the limit. The last call was of macro \
                 `{name}`. Usually a macro writes two calls of itself, so its code doubles at \
                 each level.",
                code = crate::diagnostic::DiagnosticCode::E1014,
                file = self.macros.file(&self.module),
            ));
        }
        self.tokens_written.set(total);
        Ok(())
    }

    /// Parse the tokens of an expanded macro body. A body that is one expression, with or
    /// without a `;` after it, is that expression. Any other body is read as statements, so
    /// no token of the body is dropped.
    fn parse_expanded_body(
        &self,
        tokens: &[crate::lexer::OwnedToken],
    ) -> Result<MacroBody, String> {
        use crate::lexer::TokenType;
        let lexed_tokens: Vec<_> = tokens.iter().map(|t| t.as_token()).collect();
        let mut parser = crate::parser::Parser::new(&lexed_tokens, "");
        parser.seed_locals(&self.call_locals.borrow());
        if let Ok(expr) = parser.parse_expr() {
            parser.match_token(&TokenType::Semicolon);
            if parser.check(&TokenType::Eof) {
                return Ok(MacroBody::Expr(Box::new(expr)));
            }
        }
        // A `}` after the body, as in a block, so the last statement can be a value with no `;`.
        // The tokens of a body are balanced, so the parser reaches this `}` only at the end.
        let mut block_tokens = tokens.to_vec();
        let end = block_tokens
            .iter()
            .position(|t| t.kind == OwnedTokenType::Eof)
            .unwrap_or(block_tokens.len());
        block_tokens.insert(
            end,
            crate::lexer::OwnedToken {
                kind: OwnedTokenType::RightBrace,
                line: 0,
                column: 0,
                length: 0,
                expansion: 0,
            },
        );
        let lexed_tokens: Vec<_> = block_tokens.iter().map(|t| t.as_token()).collect();
        let mut parser = crate::parser::Parser::new(&lexed_tokens, "");
        parser.seed_locals(&self.call_locals.borrow());
        let mut stmts = Vec::new();
        while !parser.check(&TokenType::RightBrace) {
            parser
                .parse_statement_into(&mut stmts)
                .map_err(|e| format!("{:?}", e))?;
        }
        Ok(MacroBody::Stmts(stmts))
    }

    fn parse_expanded_exprs(
        &self,
        tokens: &[crate::lexer::OwnedToken],
    ) -> Result<Vec<expr::Expr>, String> {
        let lexed_tokens: Vec<_> = tokens.iter().map(|t| t.as_token()).collect();
        let mut parser = crate::parser::Parser::new(&lexed_tokens, "");
        parser.seed_locals(&self.call_locals.borrow());
        let mut exprs = Vec::new();
        while !parser.check(&crate::lexer::TokenType::Eof) {
            exprs.push(parser.parse_expr().map_err(|e| format!("{:?}", e))?);
            if !parser.match_token(&crate::lexer::TokenType::Comma) {
                break;
            }
        }
        Ok(exprs)
    }

    /// Refuse a rule whose matcher names a fragment kind that does not exist.
    ///
    /// Checked before any rule is tried, rather than while matching, because a rule that
    /// fails to match is not an error -- the next rule is tried, and only when all of them
    /// fail is anything reported. An unknown kind raised there came out as "no matching rule
    /// found", which points at the call rather than at the typo in the rule.
    fn validate_matcher(&self, name: &str, matcher: &[TokenTree]) -> Result<(), String> {
        let mut tokens = Vec::new();
        for tt in matcher {
            tokens.extend(self.flatten_tt(tt));
        }
        for (i, tok) in tokens.iter().enumerate() {
            if tok.kind != OwnedTokenType::Dollar || i + 3 >= tokens.len() {
                continue;
            }
            if tokens[i + 2].kind != OwnedTokenType::Colon {
                continue;
            }
            if let OwnedTokenType::Identifier(kind) = &tokens[i + 3].kind {
                if !matches!(kind.as_ref(), "expr" | "ty" | "ident") {
                    return Err(format!(
                        "unknown macro fragment kind '{}' in macro {}: the kinds that exist \
                         are `expr`, `ty` and `ident`",
                        kind, name
                    ));
                }
            }
        }
        Ok(())
    }

    /// Transcribe one item-position macro call and parse what came out as items.
    ///
    /// The transcribed tokens are handed to a fresh parser's whole-program entry point, so a
    /// macro may produce anything that can be written at the top level -- an `impl`, a `fn`,
    /// a `struct` -- and each is parsed by the same code that parses one written by hand.
    fn expand_item_macro(
        &self,
        call: &stmt::MacroCallStmt,
    ) -> Result<crate::syntax::Program, String> {
        let caller = self.privileges(call.span.expansion);
        let (home, rules) = self.macros.rules(&caller, call.name.as_ref())?;
        let call_site = self.call_site(home, call.span);
        for rule in rules {
            self.validate_matcher(call.name.as_ref(), &rule.matcher)?;
        }
        let input_tokens = match &call.token_tree {
            TokenTree::Delimited(_, inner) => {
                let mut tokens = Vec::new();
                for i in inner {
                    tokens.extend(self.flatten_tt(i));
                }
                tokens
            }
            other => self.flatten_tt(other),
        };
        for rule in rules {
            if let Ok(captures) = self.match_rule(&rule.matcher, &input_tokens) {
                let mut transcribed =
                    self.transcribe(&rule.transcriber, &captures, call.span, call_site, home)?;
                self.count_tokens_written(call.name.as_ref(), transcribed.len())?;
                transcribed.push(crate::lexer::OwnedToken {
                    kind: OwnedTokenType::Eof,
                    line: 0,
                    column: 0,
                    length: 0,
                    expansion: 0,
                });
                let lexed: Vec<_> = transcribed.iter().map(|t| t.as_token()).collect();
                let mut parser = crate::parser::Parser::new(&lexed, "");
                return parser
                    .parse()
                    .map_err(|e| format!("macro {} did not expand to items: {:?}", call.name, e));
            }
        }
        Err(format!("No matching rule found for macro {}", call.name))
    }

    pub fn expand_module(&self, module: &mut VxModule) -> Result<(), String> {
        let mut expander = Self::new(self.macros, self.trait_defaults);
        expander.module = module.module_path.clone();
        expander.expand_module_from_zero(module)?;
        // A name can only be resolved after the macros that may declare it are expanded.
        crate::syntax::locals::number_locals_in(module);
        module.macro_call_sites = expander.call_sites.take();
        module.macro_homes = expander.homes.take();
        module.macro_written_at = expander.written_at.take();
        Ok(())
    }

    fn expand_module_from_zero(&self, module: &mut VxModule) -> Result<(), String> {
        // Item-position macro calls first, so the items they produce are expanded below like
        // any other. A produced item may call another item macro, so this drains a worklist
        // rather than walking the list once; the depth limit is what a macro that expands to
        // itself runs into, instead of the compiler running out of stack.
        let mut pending = std::mem::take(&mut module.item_macros);
        let mut rounds = 0;
        while !pending.is_empty() {
            rounds += 1;
            if rounds > 64 {
                return Err(format!(
                    "macro expansion in item position did not settle after {} rounds; a macro \
                     that expands to a call of itself is the usual cause",
                    rounds - 1
                ));
            }
            let mut next = Vec::new();
            for call in pending {
                let produced = self.expand_item_macro(&call)?;
                module.structs.extend(produced.structs);
                module.enums.extend(produced.enums);
                module.traits.extend(produced.traits);
                module.impls.extend(produced.impls);
                module.functions.extend(produced.functions);
                module.consts.extend(produced.consts);
                module.externs.extend(produced.externs);
                module.macros.extend(produced.macros);
                module.transfer_impls.extend(produced.transfer_impls);
                next.extend(produced.item_macros);
            }
            pending = next;
        }

        // Every impl the module now has, including the ones the macros above produced, gets
        // the default method bodies it did not write. This is why it happens here and not
        // where the modules are first loaded: before expansion a macro-produced impl does
        // not exist yet, and filling defaults then left it without them.
        crate::resolver::fill_trait_defaults_in(module, self.trait_defaults);

        // After the copy, so a default's signature gets the same treatment a hand-written
        // method's does. Both say `Self::Item`; from here on both say what the impl bound it to.
        crate::resolver::bind_associated_types_in(module, self.trait_defaults);

        // Expand top level decls
        for func in &mut module.functions {
            self.expand_function(func)?;
        }
        for impl_block in &mut module.impls {
            for func in &mut impl_block.methods {
                self.expand_function(func)?;
            }
        }
        // Transfer lowerings carry ordinary function bodies, so a macro call inside one must
        // expand like a macro call anywhere else -- skipping them would leave a MacroCall node
        // behind for every downstream pass to trip on (Vx#352 review finding).
        for t in &mut module.transfer_impls {
            for func in &mut t.methods {
                self.expand_function(func)?;
            }
        }
        Ok(())
    }

    fn expand_function(&self, func: &mut Function) -> Result<(), String> {
        let body = std::mem::take(&mut func.body);
        let mut new_body = Vec::with_capacity(body.len());
        for stmt in body {
            new_body.extend(self.expand_stmt(stmt)?);
        }
        func.body = new_body;
        Ok(())
    }

    fn expand_stmt(&self, mut stmt: stmt::Statement) -> Result<Vec<stmt::Statement>, String> {
        if let stmt::Statement::MacroCall(call) = stmt {
            let outer = self.depth.get();
            self.enter_macro_call(&call.name)?;
            let body = self.expand_macro_call_with_locals(
                &call.name,
                &call.token_tree,
                &call.block_tree,
                call.span,
                &call.locals,
            )?;
            let expanded_expr = match body {
                MacroBody::Expr(e) => *e,
                MacroBody::Stmts(stmts) => {
                    let mut out = Vec::with_capacity(stmts.len());
                    for s in stmts {
                        out.extend(self.expand_stmt(s)?);
                    }
                    self.depth.set(outer);
                    return Ok(out);
                }
            };
            let recursively_expanded = self.expand_expr(expanded_expr)?;
            self.depth.set(outer);
            return Ok(vec![stmt::Statement::ExprStmt(stmt::ExprStmtStmt {
                expr: recursively_expanded,
                has_semi: call.has_semi,
                span: call.span,
            })]);
        }
        // Recurse into children
        self.expand_stmt_children(&mut stmt)?;
        Ok(vec![stmt])
    }

    fn expand_stmt_children(&self, stmt: &mut stmt::Statement) -> Result<(), String> {
        match stmt {
            stmt::Statement::ExprStmt(e) => {
                e.expr = self.expand_expr(take_expr(&mut e.expr))?;
            }
            stmt::Statement::LetDecl(l) => {
                l.expr = self.expand_expr(take_expr(&mut l.expr))?;
            }
            stmt::Statement::Assign(a) => {
                a.lhs = self.expand_expr(take_expr(&mut a.lhs))?;
                a.rhs = self.expand_expr(take_expr(&mut a.rhs))?;
            }
            stmt::Statement::CompoundAssign(a) => {
                a.lhs = self.expand_expr(take_expr(&mut a.lhs))?;
                a.rhs = self.expand_expr(take_expr(&mut a.rhs))?;
            }
            stmt::Statement::Return(r) => {
                if let Some(e) = r.expr.as_mut() {
                    r.expr = Some(self.expand_expr(take_expr(e))?);
                }
            }
            stmt::Statement::Assert(a) => {
                *a.expr = self.expand_expr(take_expr(&mut a.expr))?;
            }
            stmt::Statement::Loop(l) => {
                let body = std::mem::take(&mut l.body);
                let mut new_body = Vec::with_capacity(body.len());
                for s in body {
                    new_body.extend(self.expand_stmt(s)?);
                }
                l.body = new_body;
            }
            stmt::Statement::ForLoop(f) => {
                *f.iterable = self.expand_expr(take_expr(&mut f.iterable))?;
                let body = std::mem::take(&mut f.body);
                let mut new_body = Vec::with_capacity(body.len());
                for s in body {
                    new_body.extend(self.expand_stmt(s)?);
                }
                f.body = new_body;
            }
            _ => {}
        }
        Ok(())
    }

    fn expand_expr(&self, mut expr: expr::Expr) -> Result<expr::Expr, String> {
        // When a call expands to one more call, this loop expands that call too, so a long chain
        // of calls uses no more stack. An error ends the expansion of the module, so only a
        // success restores the depth.
        let outer = self.depth.get();
        while let expr::Expr::MacroCall(call) = expr {
            self.enter_macro_call(&call.name)?;
            let body = self.expand_macro_call_with_locals(
                &call.name,
                &call.token_tree,
                &call.block_tree,
                call.span,
                &call.locals,
            )?;
            let MacroBody::Expr(expanded) = body else {
                return Err(format!(
                    "the body of macro `{name}` is not one expression, so the call at line {line} \
                     cannot give a value. Write the call as a statement of its own: `{name}!(..);`",
                    name = call.name,
                    line = call.span.line
                ));
            };
            expr = *expanded;
        }
        // Traverse and expand
        match &mut expr {
            expr::Expr::BinaryOp(b) => {
                *b.lhs = self.expand_expr(take_expr(&mut b.lhs))?;
                *b.rhs = self.expand_expr(take_expr(&mut b.rhs))?;
            }
            expr::Expr::RelationalOp(b) => {
                *b.lhs = self.expand_expr(take_expr(&mut b.lhs))?;
                *b.rhs = self.expand_expr(take_expr(&mut b.rhs))?;
            }
            expr::Expr::LogicalOp(b) => {
                *b.lhs = self.expand_expr(take_expr(&mut b.lhs))?;
                *b.rhs = self.expand_expr(take_expr(&mut b.rhs))?;
            }
            expr::Expr::Range(b) => {
                *b.start = self.expand_expr(take_expr(&mut b.start))?;
                *b.end = self.expand_expr(take_expr(&mut b.end))?;
            }
            expr::Expr::UnaryOp(u) => {
                *u.expr = self.expand_expr(take_expr(&mut u.expr))?;
            }
            expr::Expr::Borrow(u) => {
                *u.expr = self.expand_expr(take_expr(&mut u.expr))?;
            }
            expr::Expr::Dereference(u) => {
                *u.expr = self.expand_expr(take_expr(&mut u.expr))?;
            }
            expr::Expr::MemberAccess(m) => {
                *m.base = self.expand_expr(take_expr(&mut m.base))?;
            }
            expr::Expr::IndexAccess(m) => {
                *m.base = self.expand_expr(take_expr(&mut m.base))?;
                *m.index = self.expand_expr(take_expr(&mut m.index))?;
            }
            expr::Expr::Match(m) => {
                *m.expr = self.expand_expr(take_expr(&mut m.expr))?;
                for arm in &mut m.arms {
                    let body = std::mem::take(&mut arm.body);
                    let mut new_body = Vec::with_capacity(body.len());
                    for s in body {
                        new_body.extend(self.expand_stmt(s)?);
                    }
                    arm.body = new_body;
                }
            }
            expr::Expr::FunctionCall(f) => {
                for arg in &mut f.args {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
            }
            expr::Expr::MethodCall(m) => {
                *m.base = self.expand_expr(take_expr(&mut m.base))?;
                for arg in &mut m.args {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
            }
            expr::Expr::StructInit(s) => {
                for (_, e) in &mut s.fields {
                    *e = self.expand_expr(take_expr(e))?;
                }
            }
            expr::Expr::Array(a) => {
                for e in &mut a.elements {
                    *e = self.expand_expr(take_expr(e))?;
                }
            }
            expr::Expr::VecMacro(a) => {
                for e in &mut a.elements {
                    *e = self.expand_expr(take_expr(e))?;
                }
            }
            expr::Expr::If(i) => {
                *i.cond = self.expand_expr(take_expr(&mut i.cond))?;
                let body = std::mem::take(&mut i.then_block);
                let mut new_body = Vec::with_capacity(body.len());
                for s in body {
                    new_body.extend(self.expand_stmt(s)?);
                }
                i.then_block = new_body;
                if let Some(else_b) = &mut i.else_block {
                    let body = std::mem::take(else_b);
                    let mut new_body = Vec::with_capacity(body.len());
                    for s in body {
                        new_body.extend(self.expand_stmt(s)?);
                    }
                    *else_b = new_body;
                }
            }
            expr::Expr::UnsafeBlock(u) => {
                if let Some(ret) = &mut u.ret {
                    **ret = self.expand_expr(take_expr(ret))?;
                }
                let body = std::mem::take(&mut u.stmts);
                let mut new_body = Vec::with_capacity(body.len());
                for s in body {
                    new_body.extend(self.expand_stmt(s)?);
                }
                u.stmts = new_body;
                block_value_from_mlir(&mut u.stmts, &mut u.ret);
            }
            expr::Expr::TaskBlock(u) => {
                if let Some(ret) = &mut u.ret {
                    **ret = self.expand_expr(take_expr(ret))?;
                }
                let body = std::mem::take(&mut u.stmts);
                let mut new_body = Vec::with_capacity(body.len());
                for s in body {
                    new_body.extend(self.expand_stmt(s)?);
                }
                u.stmts = new_body;
                block_value_from_mlir(&mut u.stmts, &mut u.ret);
            }
            expr::Expr::ComptimeBlock(u) => {
                if let Some(ret) = &mut u.ret {
                    **ret = self.expand_expr(take_expr(ret))?;
                }
                let body = std::mem::take(&mut u.stmts);
                let mut new_body = Vec::with_capacity(body.len());
                for s in body {
                    new_body.extend(self.expand_stmt(s)?);
                }
                u.stmts = new_body;
                block_value_from_mlir(&mut u.stmts, &mut u.ret);
            }
            expr::Expr::Closure(c) => {
                *c.body = self.expand_expr(take_expr(&mut c.body))?;
            }
            expr::Expr::SpawnOn(s) => {
                if let Some(ret) = &mut s.ret {
                    **ret = self.expand_expr(take_expr(ret))?;
                }
                let body = std::mem::take(&mut s.stmts);
                let mut new_body = Vec::with_capacity(body.len());
                for st in body {
                    new_body.extend(self.expand_stmt(st)?);
                }
                s.stmts = new_body;
            }
            expr::Expr::Grad(g) => {
                for arg in &mut g.args {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
            }
            expr::Expr::Vjp(v) => {
                for arg in &mut v.args {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
                *v.cotangent = self.expand_expr(take_expr(&mut v.cotangent))?;
            }
            expr::Expr::Jvp(j_expr) => {
                for arg in &mut j_expr.args {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
                *j_expr.tangent = self.expand_expr(take_expr(&mut j_expr.tangent))?;
            }
            expr::Expr::AsCast(c) => {
                *c.expr = self.expand_expr(take_expr(&mut c.expr))?;
            }
            expr::Expr::Transfer(t) => {
                *t.expr = self.expand_expr(take_expr(&mut t.expr))?;
            }
            expr::Expr::IndirectCall(c) => {
                *c.callee = self.expand_expr(take_expr(&mut c.callee))?;
                for arg in &mut c.args {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
            }
            expr::Expr::Print(p) => {
                for arg in &mut p.args {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
            }
            expr::Expr::Println(p) => {
                for arg in &mut p.args {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
            }
            expr::Expr::EnumVariant(e) => {
                for arg in e.payload.iter_mut().flatten() {
                    *arg = self.expand_expr(take_expr(arg))?;
                }
            }
            expr::Expr::InlineMlir(m) => {
                for (_, input, _) in &mut m.inputs {
                    *input = self.expand_expr(take_expr(input))?;
                }
                for clobber in &mut m.clobbers {
                    *clobber = self.expand_expr(take_expr(clobber))?;
                }
            }
            // These hold no expression. A new kind of expression must be listed here or walked
            // above, so that a macro call inside it is expanded.
            expr::Expr::Identifier(_)
            | expr::Expr::Number(_)
            | expr::Expr::StringLiteral(_)
            | expr::Expr::TransferPredicate(_)
            | expr::Expr::MemorySpace(_)
            | expr::Expr::Topology(_)
            | expr::Expr::SizeOf(_) => {}
            expr::Expr::MacroCall(_) => unreachable!("expanded above"),
        }
        self.depth.set(outer);
        Ok(expr)
    }

    /// `expand_macro_call`, with the variables in scope at `call` known to the parsers of the
    /// expansion.
    fn expand_macro_call_with_locals(
        &self,
        name: &str,
        tt: &TokenTree,
        block_tree: &Option<TokenTree>,
        span: Span,
        locals: &[Symbol],
    ) -> Result<MacroBody, String> {
        let outer = self.call_locals.replace(locals.to_vec());
        let body = self.expand_macro_call(name, tt, block_tree, span);
        self.call_locals.replace(outer);
        body
    }

    fn expand_macro_call(
        &self,
        name: &str,
        tt: &TokenTree,
        block_tree: &Option<TokenTree>,
        span: Span,
    ) -> Result<MacroBody, String> {
        if name == "mlir" {
            return self
                .expand_mlir_macro(tt, block_tree)
                .map(|e| MacroBody::Expr(Box::new(e)));
        }

        if name == "vec" {
            return self
                .expand_vec_macro(tt)
                .map(|e| MacroBody::Expr(Box::new(e)));
        }
        if name == "print" || name == "eprint" {
            return self
                .expand_print_macro(tt, name == "eprint")
                .map(|e| MacroBody::Expr(Box::new(e)));
        }
        if name == "println" || name == "eprintln" {
            return self
                .expand_println_macro(tt, name == "eprintln")
                .map(|e| MacroBody::Expr(Box::new(e)));
        }
        if name == "print_s" || name == "println_s" {
            return self
                .expand_print_s_macro(tt, name == "println_s")
                .map(|e| MacroBody::Expr(Box::new(e)));
        }

        let caller = self.privileges(span.expansion);
        let (home, rules) = self.macros.rules(&caller, name)?;
        let call_site = self.call_site(home, span);
        for rule in rules {
            self.validate_matcher(name, &rule.matcher)?;
        }

        let input_tokens = match tt {
            TokenTree::Delimited(_, inner) => {
                let mut tokens = Vec::new();
                for i in inner {
                    tokens.extend(self.flatten_tt(i));
                }
                tokens
            }
            _ => self.flatten_tt(tt),
        };

        for rule in rules {
            if let Ok(captures) = self.match_rule(&rule.matcher, &input_tokens) {
                let mut transcribed =
                    self.transcribe(&rule.transcriber, &captures, span, call_site, home)?;
                self.count_tokens_written(name, transcribed.len())?;
                // IMPORTANT: The parser expects an EOF token at the end!
                transcribed.push(crate::lexer::OwnedToken {
                    kind: OwnedTokenType::Eof,
                    line: 0,
                    column: 0,
                    length: 0,
                    expansion: 0,
                });
                return self.parse_expanded_body(&transcribed);
            }
        }

        Err(format!("No matching rule found for macro {}", name))
    }

    fn flatten_tt(&self, tt: &TokenTree) -> Vec<crate::lexer::OwnedToken> {
        let mut tokens = Vec::new();
        match tt {
            TokenTree::Token(t) => tokens.push(t.clone()),
            TokenTree::Group(inner) => {
                for i in inner {
                    tokens.extend(self.flatten_tt(i));
                }
            }
            TokenTree::Delimited(delim, inner) => {
                let (open, close) = match delim {
                    Delimiter::Parenthesis => {
                        (OwnedTokenType::LeftParen, OwnedTokenType::RightParen)
                    }
                    Delimiter::Brace => (OwnedTokenType::LeftBrace, OwnedTokenType::RightBrace),
                    Delimiter::Bracket => {
                        (OwnedTokenType::LeftBracket, OwnedTokenType::RightBracket)
                    }
                };
                tokens.push(crate::lexer::OwnedToken {
                    kind: open,
                    line: 0,
                    column: 0,
                    length: 0,
                    expansion: 0,
                });
                for i in inner {
                    tokens.extend(self.flatten_tt(i));
                }
                tokens.push(crate::lexer::OwnedToken {
                    kind: close,
                    line: 0,
                    column: 0,
                    length: 0,
                    expansion: 0,
                });
            }
        }
        tokens
    }

    fn match_rule(
        &self,
        matcher: &[TokenTree],
        input: &[crate::lexer::OwnedToken],
    ) -> Result<HashMap<crate::symbol::Symbol, Vec<crate::lexer::OwnedToken>>, String> {
        let mut captures = HashMap::new();
        let mut matcher_tokens = Vec::new();
        for tt in matcher {
            matcher_tokens.extend(self.flatten_tt(tt));
        }

        let mut i = 0; // input index
        let mut j = 0; // matcher index

        while j < matcher_tokens.len() {
            let m_tok = &matcher_tokens[j];

            if m_tok.kind == OwnedTokenType::Dollar && j + 2 < matcher_tokens.len() {
                let name_tok = &matcher_tokens[j + 1];
                let colon_tok = &matcher_tokens[j + 2];

                if let OwnedTokenType::Identifier(name) = &name_tok.kind {
                    if colon_tok.kind == OwnedTokenType::Colon && j + 3 < matcher_tokens.len() {
                        let kind_tok = &matcher_tokens[j + 3];
                        if let OwnedTokenType::Identifier(kind) = &kind_tok.kind {
                            // Match a meta-variable. `ident` takes exactly one token. `expr`
                            // and `ty` take the tokens up to the next token the matcher names,
                            // outside brackets: the `,` of `f(1, 2)` stays in the capture. A
                            // `ty` also counts `<..>`, so that it takes `Tensor<f32, [4]>`. An
                            // `expr` cannot, because its `<` can be a comparison. A `,` outside
                            // brackets ends an `expr`, so a rule for 2 values does not fit a
                            // call with 3. Nothing here parses the capture, and an error
                            // shows where the capture is used.
                            if kind.as_ref() == "ident" {
                                if i >= input.len() {
                                    return Err("Input ended unexpectedly".to_string());
                                }
                                captures.insert(name.clone(), vec![input[i].clone()]);
                                i += 1;
                                j += 4;
                                continue;
                            }
                            if kind.as_ref() == "expr" || kind.as_ref() == "ty" {
                                let is_ty = kind.as_ref() == "ty";
                                let next = matcher_tokens.get(j + 4).map(|t| &t.kind);
                                let mut depth = 0usize;
                                let mut captured = Vec::new();
                                while i < input.len() {
                                    let k = &input[i].kind;
                                    if depth == 0
                                        && (Some(k) == next
                                            || (!is_ty && *k == OwnedTokenType::Comma))
                                    {
                                        break;
                                    }
                                    match k {
                                        OwnedTokenType::LeftParen
                                        | OwnedTokenType::LeftBracket
                                        | OwnedTokenType::LeftBrace => depth += 1,
                                        OwnedTokenType::LeftAngle if is_ty => depth += 1,
                                        OwnedTokenType::RightParen
                                        | OwnedTokenType::RightBracket
                                        | OwnedTokenType::RightBrace => {
                                            depth = depth.saturating_sub(1)
                                        }
                                        OwnedTokenType::RightAngle if is_ty => {
                                            depth = depth.saturating_sub(1)
                                        }
                                        _ => {}
                                    }
                                    captured.push(input[i].clone());
                                    i += 1;
                                }
                                // Keep an `expr` of more than one token together, as Rust
                                // does: `$x * $x` with `a + b` must be `(a + b) * (a + b)`.
                                // Each parenthesis takes the position of the token next to it.
                                if !is_ty && captured.len() > 1 {
                                    let first = &captured[0];
                                    let last = &captured[captured.len() - 1];
                                    let open = crate::lexer::OwnedToken {
                                        kind: OwnedTokenType::LeftParen,
                                        length: 1,
                                        ..first.clone()
                                    };
                                    let close = crate::lexer::OwnedToken {
                                        kind: OwnedTokenType::RightParen,
                                        column: last.column + last.length,
                                        length: 1,
                                        ..last.clone()
                                    };
                                    captured.insert(0, open);
                                    captured.push(close);
                                }
                                captures.insert(name.clone(), captured);
                                j += 4;
                                continue;
                            }
                        }
                    }
                }
            }

            // Literal match
            if i >= input.len() {
                return Err("Input ended unexpectedly".to_string());
            }
            if matcher_tokens[j].kind != input[i].kind {
                return Err(format!(
                    "Token mismatch: expected {:?}, got {:?}",
                    matcher_tokens[j].kind, input[i].kind
                ));
            }
            i += 1;
            j += 1;
        }

        if i < input.len() {
            return Err("Trailing input tokens".to_string());
        }

        Ok(captures)
    }

    /// Where to report the code that a call at `span` of a macro of `home` writes: the call,
    /// when another module declares the macro. A call in code that an expansion wrote is reported
    /// where that code is reported.
    fn call_site(&self, home: &Symbol, span: Span) -> Option<Span> {
        if *home == self.module {
            return None;
        }
        let outer = span
            .expansion
            .checked_sub(1)
            .and_then(|i| self.call_sites.borrow().get(i as usize).copied().flatten());
        Some(outer.unwrap_or(span))
    }

    /// The module whose privileges a token of expansion `expansion` has: the module that
    /// defines the macro for a token of its body, and the caller's for a token of an argument.
    fn privileges(&self, expansion: u32) -> Symbol {
        let home = expansion
            .checked_sub(1)
            .and_then(|i| self.homes.borrow().get(i as usize).cloned().flatten());
        home.unwrap_or_else(|| self.module.clone())
    }

    /// A new expansion id, for tokens that are reported at `call_site`, have the privileges
    /// of `home`, and stand at `written_at` in the file of `home` when it is not `None`.
    fn new_expansion(
        &self,
        call_site: Option<Span>,
        home: Symbol,
        written_at: Option<Span>,
    ) -> u32 {
        let id = self.expansions.get() + 1;
        self.expansions.set(id);
        let mut call_sites = self.call_sites.borrow_mut();
        call_sites.push(call_site);
        assert_eq!(
            call_sites.len(),
            id as usize,
            "one call site for each expansion"
        );
        let mut homes = self.homes.borrow_mut();
        homes.push((home != self.module).then_some(home));
        assert_eq!(homes.len(), id as usize, "one home for each expansion");
        let mut places = self.written_at.borrow_mut();
        places.push(written_at);
        assert_eq!(places.len(), id as usize, "one place for each expansion");
        id
    }

    /// The tokens of one expansion of a macro of `home`, called at `call`. `call_site` is where
    /// to report the code that they make.
    fn transcribe(
        &self,
        transcriber: &[TokenTree],
        captures: &HashMap<crate::symbol::Symbol, Vec<crate::lexer::OwnedToken>>,
        call: Span,
        call_site: Option<Span>,
        home: &Symbol,
    ) -> Result<Vec<crate::lexer::OwnedToken>, String> {
        let mut tokens = Vec::new();
        // For each token: `None` when the macro body wrote it, or the expansion id it had in the
        // argument of the call.
        let mut origins: Vec<Option<u32>> = Vec::new();
        let mut transcriber_tokens = Vec::new();
        for tt in transcriber {
            transcriber_tokens.extend(self.flatten_tt(tt));
        }

        // A capture wider than its `$name` moves the rest of that line right, so `$t to`
        // with `f16` reads `f16 to`, not `f16to`: (line, columns moved).
        let mut shift: (usize, isize) = (0, 0);
        let mut j = 0;
        while j < transcriber_tokens.len() {
            let mut m_tok = transcriber_tokens[j].clone();
            if m_tok.line != 0 && m_tok.line == shift.0 {
                m_tok.column = m_tok.column.saturating_add_signed(shift.1);
            }
            let m_tok = &m_tok;
            if m_tok.kind == OwnedTokenType::Dollar && j + 1 < transcriber_tokens.len() {
                let name_tok = &transcriber_tokens[j + 1];
                if let OwnedTokenType::Identifier(name) = &name_tok.kind {
                    if let Some(captured) = captures.get(name) {
                        // Move the capture to where `$name` stood, keeping the tokens'
                        // offsets from each other. An `mlir!` block is rebuilt from token
                        // positions, so a capture still carrying the call site's line
                        // lands away from the rest of the block; and adjacency within the
                        // capture matters, since a nested `add_one!(x)` is a call only
                        // when the `!` touches the name.
                        let anchor = captured.first().map(|t| (t.line, t.column));
                        for tok in captured {
                            let mut placed = tok.clone();
                            if let Some((base_line, base_col)) = anchor {
                                // A synthesized token carries no position and is left alone.
                                if placed.line != 0 {
                                    let line_off = placed.line.saturating_sub(base_line);
                                    placed.line = m_tok.line + line_off;
                                    if line_off == 0 {
                                        placed.column =
                                            m_tok.column + placed.column.saturating_sub(base_col);
                                    }
                                }
                            }
                            origins.push(Some(placed.expansion));
                            tokens.push(placed);
                        }
                        let one_line = captured.iter().all(|t| t.line == 0)
                            || captured.iter().all(|t| t.line == anchor.map_or(0, |a| a.0));
                        if let (true, Some(last)) = (one_line, tokens.last()) {
                            if m_tok.line != 0 && last.line == m_tok.line {
                                let name_end = (name_tok.column + name_tok.length) as isize;
                                let capture_end = (last.column + last.length) as isize;
                                shift = (m_tok.line, capture_end - name_end);
                            }
                        }
                        j += 2;
                        continue;
                    }
                }
            }
            origins.push(None);
            tokens.push(m_tok.clone());
            j += 1;
        }

        // Append EOF to ensure parser completes
        origins.push(None);
        tokens.push(crate::lexer::OwnedToken {
            kind: OwnedTokenType::Eof,
            line: 0,
            column: 0,
            length: 0,
            expansion: 0,
        });

        // Two expansions of one macro give their tokens the same positions, so the id is
        // what keeps their nodes apart. The tokens of the body get one id, with the privileges
        // of `home`. The tokens of an argument get another id for each id that they had, with
        // the privileges that they had.
        let body = self.new_expansion(call_site, home.clone(), None);
        let mut argument_ids: Vec<(u32, u32)> = Vec::new();
        for (tok, origin) in tokens.iter_mut().zip(origins) {
            tok.expansion = match origin {
                None => body,
                Some(old) => match argument_ids.iter().find(|(o, _)| *o == old) {
                    Some((_, new)) => *new,
                    None => {
                        // The tokens of an argument now stand where the body of the macro uses
                        // them. Keep a place in the file that wrote them: the call that holds
                        // them there.
                        let written_at = self.written_at(old).unwrap_or(call);
                        let writer = self.privileges(old);
                        let new = self.new_expansion(call_site, writer, Some(written_at));
                        argument_ids.push((old, new));
                        new
                    }
                },
            };
        }
        Ok(tokens)
    }

    /// The place of the tokens of expansion `expansion` in the file of their writer, when their
    /// own places are in another file.
    fn written_at(&self, expansion: u32) -> Option<Span> {
        let i = expansion.checked_sub(1)?;
        self.written_at.borrow().get(i as usize).copied().flatten()
    }

    fn expand_vec_macro(&self, tt: &TokenTree) -> Result<expr::Expr, String> {
        let elements = match tt {
            TokenTree::Delimited(_, inner) => inner,
            _ => return Err("Expected delimited token tree for vec!".to_string()),
        };
        let mut tokens = Vec::new();
        for t in elements {
            tokens.extend(self.flatten_tt(t));
        }
        tokens.push(crate::lexer::OwnedToken {
            kind: OwnedTokenType::Eof,
            line: 0,
            column: 0,
            length: 0,
            expansion: 0,
        });
        let exprs = self.parse_expanded_exprs(&tokens)?;
        Ok(expr::Expr::VecMacro(expr::VecMacroExpr {
            elements: exprs,
            span: Span::default(),
        }))
    }

    fn expand_print_macro(&self, tt: &TokenTree, to_stderr: bool) -> Result<expr::Expr, String> {
        let elements = match tt {
            TokenTree::Delimited(_, inner) => inner,
            _ => return Err("Expected delimited token tree for print!".to_string()),
        };
        let mut tokens = Vec::new();
        for t in elements {
            tokens.extend(self.flatten_tt(t));
        }
        tokens.push(crate::lexer::OwnedToken {
            kind: OwnedTokenType::Eof,
            line: 0,
            column: 0,
            length: 0,
            expansion: 0,
        });
        let exprs = self.parse_expanded_exprs(&tokens)?;
        let name = if to_stderr { "eprint!" } else { "print!" };
        let (args, precisions) = interleave_format_args(exprs, name)?;
        Ok(expr::Expr::Print(expr::PrintExpr {
            args,
            span: Span::default(),
            to_stderr,
            precisions,
        }))
    }

    fn expand_println_macro(&self, tt: &TokenTree, to_stderr: bool) -> Result<expr::Expr, String> {
        let elements = match tt {
            TokenTree::Delimited(_, inner) => inner,
            _ => return Err("Expected delimited token tree for println!".to_string()),
        };
        let mut tokens = Vec::new();
        for t in elements {
            tokens.extend(self.flatten_tt(t));
        }
        tokens.push(crate::lexer::OwnedToken {
            kind: OwnedTokenType::Eof,
            line: 0,
            column: 0,
            length: 0,
            expansion: 0,
        });
        let exprs = self.parse_expanded_exprs(&tokens)?;
        let name = if to_stderr { "eprintln!" } else { "println!" };
        let (args, precisions) = interleave_format_args(exprs, name)?;
        Ok(expr::Expr::Println(expr::PrintlnExpr {
            args,
            span: Span::default(),
            to_stderr,
            precisions,
        }))
    }

    /// `print_s!(w, ..)` and `println_s!(w, ..)` print as `print!` and `println!` do, but they
    /// need the right to print: `w` is a `Stdout` or a `Stderr`, or a reference to one. Only
    /// `std::io` can make them.
    /// The macro is `if w.is_standard_error() { eprint!(..) } else { print!(..) }`, so another
    /// `w` gets an error for the method.
    fn expand_print_s_macro(&self, tt: &TokenTree, newline: bool) -> Result<expr::Expr, String> {
        let name = if newline { "println_s!" } else { "print_s!" };
        let elements = match tt {
            TokenTree::Delimited(_, inner) => inner,
            _ => return Err(format!("Expected delimited token tree for {name}")),
        };
        let mut tokens = Vec::new();
        for t in elements {
            tokens.extend(self.flatten_tt(t));
        }
        tokens.push(crate::lexer::OwnedToken {
            kind: OwnedTokenType::Eof,
            line: 0,
            column: 0,
            length: 0,
            expansion: 0,
        });
        let mut exprs = self.parse_expanded_exprs(&tokens)?;
        if exprs.is_empty() {
            return Err(format!(
                "{name} needs the right to print first: a `Stdout` or a `Stderr`, or a reference \
                 to one, as in `{name}(root.stdout, \"..\")`"
            ));
        }
        if matches!(exprs[0], expr::Expr::StringLiteral(_)) {
            return Err(format!(
                "{name} needs the right to print before the text: a `Stdout` or a `Stderr`, or a \
                 reference to one, as in `{name}(root.stdout, \"..\")`"
            ));
        }
        let writer = exprs.remove(0);
        let (args, precisions) = interleave_format_args(exprs, name)?;
        let print = |to_stderr: bool| {
            let e = if newline {
                expr::Expr::Println(expr::PrintlnExpr {
                    args: args.clone(),
                    span: Span::default(),
                    to_stderr,
                    precisions: precisions.clone(),
                })
            } else {
                expr::Expr::Print(expr::PrintExpr {
                    args: args.clone(),
                    span: Span::default(),
                    to_stderr,
                    precisions: precisions.clone(),
                })
            };
            vec![stmt::Statement::ExprStmt(stmt::ExprStmtStmt {
                expr: e,
                has_semi: true,
                span: Span::default(),
            })]
        };
        let span = writer.span();
        let cond = expr::Expr::MethodCall(expr::MethodCallExpr::new(
            Box::new(writer),
            "is_standard_error".into(),
            None,
            Vec::new(),
            span,
        ));
        Ok(expr::Expr::If(expr::IfExpr::new(
            false,
            Box::new(cond),
            print(true),
            Some(print(false)),
            span,
        )))
    }

    fn expand_mlir_macro(
        &self,
        tt: &TokenTree,
        block_tree: &Option<TokenTree>,
    ) -> Result<expr::Expr, String> {
        let mut inputs = Vec::new();
        let mut clobbers = Vec::new();
        let mut returns = None;
        let mut dialects = Vec::new();
        let mut ensures = Vec::new();
        let mut threads = None;

        let tokens = match tt {
            TokenTree::Delimited(_, inner) => {
                let mut t = Vec::new();
                for i in inner {
                    t.extend(self.flatten_tt(i));
                }
                t.push(crate::lexer::OwnedToken {
                    kind: crate::lexer::OwnedTokenType::Eof,
                    line: 0,
                    column: 0,
                    length: 0,
                    expansion: 0,
                });
                t
            }
            _ => return Err("Expected delimited token tree for mlir!".to_string()),
        };

        let lexed_tokens: Vec<_> = tokens.iter().map(|t| t.as_token()).collect();
        let mut parser = crate::parser::Parser::new(&lexed_tokens, "");
        parser.seed_locals(&self.call_locals.borrow());

        while !parser.check(&crate::lexer::TokenType::Eof) {
            let field_name = match &parser.advance().kind {
                crate::lexer::TokenType::Identifier(ident) => ident.to_string(),
                crate::lexer::TokenType::Ensures => "ensures".to_string(),
                _ => {
                    return Err(
                        "Expected 'inputs', 'clobbers', 'returns', 'dialects', 'ensures' or \
                         'threads'"
                            .to_string(),
                    )
                }
            };
            parser
                .consume(&crate::lexer::TokenType::Colon, "Expected ':'")
                .map_err(|e| e.format("", None))?;

            match field_name.as_ref() {
                "inputs" => {
                    parser
                        .consume(&crate::lexer::TokenType::LeftParen, "Expected '('")
                        .map_err(|e| e.format("", None))?;
                    if !parser.check(&crate::lexer::TokenType::RightParen) {
                        loop {
                            // An MLIR value name: `%arg`. Until `%` was the remainder
                            // operator nothing else in the language spelled it, so it arrived
                            // here as `Unknown('%')`; it is an ordinary token now.
                            let is_percent = match parser.peek().kind {
                                crate::lexer::TokenType::Percent => {
                                    parser.advance();
                                    true
                                }
                                _ => false,
                            };
                            let arg_name = match &parser.advance().kind {
                                crate::lexer::TokenType::Identifier(ident) => {
                                    if is_percent {
                                        format!("%{}", ident)
                                    } else {
                                        ident.to_string()
                                    }
                                }
                                _ => return Err("Expected identifier in inputs".to_string()),
                            };
                            parser
                                .consume(&crate::lexer::TokenType::Equals, "Expected '='")
                                .map_err(|e| e.format("", None))?;
                            let expr = parser.parse_expr().map_err(|e| e.format("", None))?;
                            parser
                                .consume(&crate::lexer::TokenType::Colon, "Expected ':'")
                                .map_err(|e| e.format("", None))?;

                            let mut ty_str = String::new();
                            let mut angle_depth = 0;
                            // Keep the gaps the source had. Gluing the tokens together turned
                            // `memref<N x M x f32>` into one word, and a type parameter that is
                            // not a word of its own cannot be substituted (Vx#414).
                            let mut prev_end = 0;
                            while !parser.check(&crate::lexer::TokenType::Eof) {
                                if angle_depth == 0
                                    && (parser.check(&crate::lexer::TokenType::Comma)
                                        || parser.check(&crate::lexer::TokenType::RightParen))
                                {
                                    break;
                                }
                                let tok = parser.advance();
                                if tok.kind == crate::lexer::TokenType::LeftAngle {
                                    angle_depth += 1;
                                } else if tok.kind == crate::lexer::TokenType::RightAngle {
                                    angle_depth -= 1;
                                }
                                if prev_end > 0 && tok.column > prev_end {
                                    ty_str.push(' ');
                                }
                                prev_end = tok.column + tok.length;
                                ty_str.push_str(&tok.kind.to_string());
                            }
                            inputs.push((arg_name.into(), expr, ty_str));

                            if !parser.match_token(&crate::lexer::TokenType::Comma) {
                                break;
                            }
                        }
                    }
                    parser
                        .consume(&crate::lexer::TokenType::RightParen, "Expected ')'")
                        .map_err(|e| e.format("", None))?;
                }
                "clobbers" => {
                    parser
                        .consume(&crate::lexer::TokenType::LeftBracket, "Expected '['")
                        .map_err(|e| e.format("", None))?;
                    if !parser.check(&crate::lexer::TokenType::RightBracket) {
                        loop {
                            clobbers.push(parser.parse_expr().map_err(|e| e.format("", None))?);
                            if !parser.match_token(&crate::lexer::TokenType::Comma) {
                                break;
                            }
                        }
                    }
                    parser
                        .consume(&crate::lexer::TokenType::RightBracket, "Expected ']'")
                        .map_err(|e| e.format("", None))?;
                }
                // What the block writes, as `atomic(t)` clauses. The race proof of an `across`
                // loop reads them in place of the MLIR.
                "ensures" => {
                    parser
                        .consume(&crate::lexer::TokenType::LeftBracket, "Expected '['")
                        .map_err(|e| e.format("", None))?;
                    if !parser.check(&crate::lexer::TokenType::RightBracket) {
                        loop {
                            ensures.push(parser.parse_expr().map_err(|e| e.format("", None))?);
                            if !parser.match_token(&crate::lexer::TokenType::Comma) {
                                break;
                            }
                        }
                    }
                    parser
                        .consume(&crate::lexer::TokenType::RightBracket, "Expected ']'")
                        .map_err(|e| e.format("", None))?;
                }
                "returns" => {
                    if parser.match_token(&crate::lexer::TokenType::Identifier("void")) {
                        returns = None;
                    } else {
                        returns = Some(parser.parse_type().map_err(|e| e.format("", None))?);
                    }
                }
                "dialects" => {
                    parser
                        .consume(&crate::lexer::TokenType::LeftBracket, "Expected '['")
                        .map_err(|e| e.format("", None))?;
                    if !parser.check(&crate::lexer::TokenType::RightBracket) {
                        loop {
                            match &parser.advance().kind {
                                crate::lexer::TokenType::StringLiteral(lit) => {
                                    dialects.push(lit.to_string());
                                }
                                _ => return Err("Expected string literal in dialects".to_string()),
                            }
                            if !parser.match_token(&crate::lexer::TokenType::Comma) {
                                break;
                            }
                        }
                    }
                    parser
                        .consume(&crate::lexer::TokenType::RightBracket, "Expected ']'")
                        .map_err(|e| e.format("", None))?;
                }
                // Every thread of a threadgroup of at least this many runs the block.
                "threads" => match &parser.advance().kind {
                    crate::lexer::TokenType::Number(n) => match n.parse::<u32>() {
                        Ok(n) if n > 0 => threads = Some(n),
                        _ => {
                            return Err(format!(
                                "`threads` of an mlir! block is a number of threads above 0, \
                                 not '{n}'"
                            ))
                        }
                    },
                    _ => return Err("`threads` of an mlir! block is a number".to_string()),
                },
                _ => return Err(format!("Unknown field '{}' in mlir! macro", field_name)),
            }

            parser.match_token(&crate::lexer::TokenType::Comma);
        }

        let block_str = if let Some(TokenTree::Delimited(_, inner)) = block_tree {
            let mut t = Vec::new();
            for i in inner {
                t.extend(self.flatten_tt(i));
            }

            let mut s = String::new();
            let mut current_line = 0;
            let mut current_col = 0;

            for tok in t {
                // A string goes to MLIR with MLIR's escapes. One with an escape that Vx does not
                // know, such as `\0A`, is already as it was written.
                let text = match &tok.kind {
                    crate::lexer::TokenTypeBase::StringLiteral(s) => {
                        format!("\"{}\"", mlir_escaped(s))
                    }
                    kind => kind.to_string(),
                };
                // A delimiter synthesized when the token tree was built carries no position.
                // Laying one out by column drove the rest of its line hundreds of columns to
                // the right, and the block stopped parsing (Vx#414).
                if tok.line == 0 {
                    s.push_str(&text);
                    current_col += text.chars().count();
                    continue;
                }

                if current_line == 0 {
                    current_line = tok.line;
                    current_col = tok.column;
                }

                if tok.line > current_line {
                    for _ in 0..(tok.line - current_line) {
                        s.push('\n');
                    }
                    current_col = 1;
                    current_line = tok.line;
                }

                if tok.column > current_col {
                    for _ in 0..(tok.column - current_col) {
                        s.push(' ');
                    }
                }

                s.push_str(&text);
                current_col = tok.column + tok.length;
            }
            s
        } else {
            return Err("mlir! macro requires a trailing block".to_string());
        };

        // The macro's own position, so a block that fails to parse can be pointed at. A
        // default span reported every one of them at 0:0 (Vx#414).
        let span = tokens
            .first()
            .map(|t| Span {
                line: t.line,
                column: t.column,
                length: t.length,
                expansion: t.expansion,
            })
            .unwrap_or_default();

        Ok(expr::Expr::InlineMlir(expr::InlineMlirExpr {
            inputs,
            clobbers,
            returns,
            dialects,
            ensures,
            threads,
            block_str,
            span,
        }))
    }
}

/// The parser reads `mlir!(..) { .. }` at the start of a statement as a macro statement, so a
/// block that ends with one has it as its last statement and no value. A last `mlir!` block with a
/// result and no `;` is the value of the block, as any other last expression is.
fn block_value_from_mlir(stmts: &mut Vec<stmt::Statement>, ret: &mut Option<Box<expr::Expr>>) {
    if ret.is_some() {
        return;
    }
    if let Some(stmt::Statement::ExprStmt(stmt::ExprStmtStmt {
        expr: expr::Expr::InlineMlir(m),
        has_semi: false,
        ..
    })) = stmts.last()
    {
        if m.returns.is_some() {
            let Some(stmt::Statement::ExprStmt(e)) = stmts.pop() else {
                unreachable!("matched above")
            };
            *ret = Some(Box::new(e.expr));
        }
    }
}

/// `s` as an MLIR string literal writes it, without the quotes.
fn mlir_escaped(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => out.push_str(&format!("\\{:02X}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
