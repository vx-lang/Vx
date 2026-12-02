//===- formatter.rs - Vx Compiler ------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides the core logic for the Vx code formatter.
// It iterates over token streams produced by the lexer and applies intelligent
// spacing, indentation, and line-wrapping rules to generate idiomatic and
// readable Vx source code.
//
//===----------------------------------------------------------------------===//
use crate::lexer::{Lexer, Token, TokenType};
use std::collections::HashMap;

pub fn format_file(content: &str, indent_spaces: usize) -> String {
    let mut lexer = Lexer::new_with_comments(content);
    let tokens = lexer.tokenize();

    if let Some(token) = tokens.first() {
        if let TokenType::Comment(c) | TokenType::DocComment(c) = &token.kind {
            if c.contains("//! vx-format: OFF") {
                return content.to_string();
            }
        }
    }

    // A file that does not lex, such as one that ends inside a string, is left as it is: an
    // unknown token is written back as one character, which would lose the rest of its text.
    if first_unknown_token(&tokens).is_some() {
        return content.to_string();
    }

    let tokens = normalize_and_expand_blocks(tokens, indent_spaces);
    let tokens = adjust_spacing(tokens);
    emit_formatted_string(tokens, indent_spaces, content.len())
}

/// The line and column of the first unknown token that stops `format_file`, if there is one.
pub fn unformattable_position(content: &str) -> Option<(usize, usize)> {
    let tokens = Lexer::new_with_comments(content).tokenize();
    first_unknown_token(&tokens).map(|t| (t.line, t.column))
}

/// The first unknown token outside the `{ .. }` block of an `mlir!` call. MLIR writes the first
/// result of an operation as `%r#0`, and the lexer reads that `#` as unknown. An unknown token
/// in that block is one character, and the formatter writes it back as it is.
fn first_unknown_token<'t, 'a>(tokens: &'t [Token<'a>]) -> Option<&'t Token<'a>> {
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i].kind {
            TokenType::Unknown(_) => return Some(&tokens[i]),
            TokenType::Identifier("mlir") => {
                if let Some((open, close)) = mlir_block(tokens, i) {
                    if let Some(t) = first_unknown_token(&tokens[i + 1..open]) {
                        return Some(t);
                    }
                    assert!(
                        tokens[open..close].iter().all(|t| match t.kind {
                            TokenType::Unknown(c) => t.length == c.len_utf8(),
                            _ => true,
                        }),
                        "an unknown token in an mlir! block is longer than one character"
                    );
                    i = close;
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// For an `mlir!(..) { .. }` call whose name is at `start`, the indexes of the `{` and the `}` of
/// its block.
fn mlir_block(tokens: &[Token], start: usize) -> Option<(usize, usize)> {
    let next_code = |from: usize| {
        (from..tokens.len()).find(|&j| {
            !matches!(
                tokens[j].kind,
                TokenType::Whitespace(_) | TokenType::Comment(_) | TokenType::DocComment(_)
            )
        })
    };
    let closing = |open: usize, left: TokenType, right: TokenType| {
        let mut depth = 0;
        for (j, token) in tokens.iter().enumerate().skip(open) {
            if token.kind == left {
                depth += 1;
            } else if token.kind == right {
                depth -= 1;
                if depth == 0 {
                    return Some(j);
                }
            }
        }
        None
    };

    if tokens.get(start + 1)?.kind != TokenType::Bang {
        return None;
    }
    let arguments = next_code(start + 2)?;
    if tokens[arguments].kind != TokenType::LeftParen {
        return None;
    }
    let block = next_code(closing(arguments, TokenType::LeftParen, TokenType::RightParen)? + 1)?;
    if tokens[block].kind != TokenType::LeftBrace {
        return None;
    }
    Some((
        block,
        closing(block, TokenType::LeftBrace, TokenType::RightBrace)?,
    ))
}

/// Counts the indentation level that `emit_formatted_string` gives a line, with the same rules:
/// one level for each open `{`, and for each open `[` whose line ends after it.
#[derive(Default)]
struct IndentLevel {
    scanned: usize,
    level: usize,
    brackets: Vec<bool>,
}

impl IndentLevel {
    /// Counts the brackets in `tokens[self.scanned..end]`. The tokens before `end` must not change.
    fn advance(&mut self, tokens: &[Token], end: usize) {
        assert!(
            self.scanned <= end,
            "the indentation was counted past this token"
        );
        for k in self.scanned..end {
            match tokens[k].kind {
                TokenType::LeftBrace => self.level += 1,
                TokenType::RightBrace => self.level = self.level.saturating_sub(1),
                TokenType::LeftBracket => {
                    let rows_below = matches!(
                        tokens.get(k + 1).map(|t| &t.kind),
                        Some(TokenType::Whitespace(ws)) if ws.contains('\n')
                    );
                    self.level += rows_below as usize;
                    self.brackets.push(rows_below);
                }
                TokenType::RightBracket => {
                    let rows_below = self.brackets.pop() == Some(true);
                    self.level = self.level.saturating_sub(rows_below as usize);
                }
                _ => {}
            }
        }
        self.scanned = end;
    }

    /// The level of a line that starts with `line`, after `advance` counted the lines above it.
    /// A line that starts with a `}`, or with the `]` of a multi-line array, is one level out.
    fn level_of_line(&self, line: &[Token]) -> usize {
        let closes = match line.first().map(|t| &t.kind) {
            Some(TokenType::RightBrace) => true,
            Some(TokenType::RightBracket) => self.brackets.last() == Some(&true),
            _ => false,
        };
        self.level.saturating_sub(closes as usize)
    }
}

fn normalize_and_expand_blocks(mut tokens: Vec<Token>, indent_spaces: usize) -> Vec<Token> {
    // Pass 1a: Ensure spaces before `{`
    let off = in_off_region(&tokens);
    let mut spaced_tokens: Vec<Token> = Vec::with_capacity(tokens.len() + 10);
    for (idx, token) in tokens.iter().enumerate() {
        if matches!(token.kind, TokenType::LeftBrace)
            && !off[idx]
            && !spaced_tokens.is_empty()
            && !matches!(spaced_tokens.last().unwrap().kind, TokenType::Whitespace(_))
        {
            spaced_tokens.push(Token {
                kind: TokenType::Whitespace(" "),
                line: token.line,
                column: token.column,
                length: 1,
                expansion: token.expansion,
            });
        }
        spaced_tokens.push(token.clone());
    }
    tokens = spaced_tokens;

    // Pass 1b: Match braces in O(N) using a stack
    let mut stack = Vec::new();
    let mut left_to_right = HashMap::new();
    let mut right_to_left = HashMap::new();
    for (idx, token) in tokens.iter().enumerate() {
        match token.kind {
            TokenType::LeftBrace => stack.push(idx),
            TokenType::RightBrace => {
                if let Some(lb_idx) = stack.pop() {
                    left_to_right.insert(lb_idx, idx);
                    right_to_left.insert(idx, lb_idx);
                }
            }
            _ => {}
        }
    }

    // Pass 1c: Process blocks (collapsing `unsafe` or expanding others)
    let off = in_off_region(&tokens);
    let mut new_tokens: Vec<Token> = Vec::with_capacity(tokens.len() + 20);
    let mut indent = IndentLevel::default();
    let mut i = 0;
    while i < tokens.len() {
        if off[i] {
            // A brace in an OFF region stays as it is.
        } else if let TokenType::LeftBrace = tokens[i].kind {
            if let Some(&rb_idx) = left_to_right.get(&i) {
                let lb_idx = i;
                let has_newline = tokens[(lb_idx + 1)..rb_idx].iter().any(|t| {
                    if let TokenType::Whitespace(ws) = t.kind {
                        ws.contains('\n')
                    } else {
                        false
                    }
                });

                let mut is_unsafe_block = false;
                for j in (0..new_tokens.len()).rev() {
                    match new_tokens[j].kind {
                        TokenType::Whitespace(_)
                        | TokenType::Comment(_)
                        | TokenType::DocComment(_) => continue,
                        TokenType::Unsafe => {
                            is_unsafe_block = true;
                            break;
                        }
                        _ => break,
                    }
                }

                // A line comment inside runs to the end of its line, so a block holding one is
                // never put on one line: the comment would swallow the code after it.
                let holds_comment = tokens[lb_idx..=rb_idx]
                    .iter()
                    .any(|t| matches!(t.kind, TokenType::Comment(_) | TokenType::DocComment(_)));
                if is_unsafe_block && !holds_comment {
                    // Measure the line as the emitter writes it: with the indentation it gives,
                    // not the indentation of the input. Else the result depends on the input.
                    let line_start = new_tokens
                        .iter()
                        .rposition(
                            |t| matches!(t.kind, TokenType::Whitespace(ws) if ws.contains('\n')),
                        )
                        .map_or(0, |k| k + 1);
                    indent.advance(&new_tokens, line_start);
                    let line = &new_tokens[line_start..];
                    // The emitter drops the spaces at the start of a line.
                    let first = line
                        .iter()
                        .position(|t| !matches!(t.kind, TokenType::Whitespace(_)))
                        .unwrap_or(line.len());
                    let mut collapsed_len = indent.level_of_line(&line[first..]) * indent_spaces;
                    collapsed_len += line[first..].iter().map(|t| t.length).sum::<usize>();
                    for t in &tokens[lb_idx..=rb_idx] {
                        if let TokenType::Whitespace(ws) = t.kind {
                            if ws.contains('\n') {
                                collapsed_len += 1;
                            } else {
                                collapsed_len += t.length;
                            }
                        } else {
                            collapsed_len += t.length;
                        }
                    }

                    if collapsed_len + 2 <= 80 {
                        // Collapse it! Replace all newlines inside with spaces.
                        new_tokens.push(tokens[lb_idx].clone());

                        if !matches!(tokens[lb_idx + 1].kind, TokenType::Whitespace(_)) {
                            new_tokens.push(Token {
                                kind: TokenType::Whitespace(" "),
                                line: tokens[lb_idx].line,
                                column: tokens[lb_idx].column,
                                length: 1,
                                expansion: tokens[lb_idx].expansion,
                            });
                        }

                        for token in &tokens[(lb_idx + 1)..rb_idx] {
                            let mut t = token.clone();
                            if let TokenType::Whitespace(ref mut ws) = t.kind {
                                if ws.contains('\n') {
                                    *ws = " ";
                                }
                            }
                            new_tokens.push(t);
                        }

                        if !matches!(new_tokens.last().unwrap().kind, TokenType::Whitespace(_)) {
                            new_tokens.push(Token {
                                kind: TokenType::Whitespace(" "),
                                line: tokens[rb_idx].line,
                                column: tokens[rb_idx].column,
                                length: 1,
                                expansion: tokens[rb_idx].expansion,
                            });
                        }

                        new_tokens.push(tokens[rb_idx].clone());
                        i = rb_idx + 1;
                        continue;
                    }
                }

                let has_non_ws = tokens[(lb_idx + 1)..rb_idx].iter().any(|t| {
                    !matches!(
                        t.kind,
                        TokenType::Whitespace(_) | TokenType::Comment(_) | TokenType::DocComment(_)
                    )
                });

                if !has_newline && has_non_ws {
                    new_tokens.push(tokens[lb_idx].clone());

                    if matches!(tokens[lb_idx + 1].kind, TokenType::Whitespace(_)) {
                        let mut t = tokens[lb_idx + 1].clone();
                        t.kind = TokenType::Whitespace("\n");
                        new_tokens.push(t);
                        i = lb_idx + 2;
                    } else {
                        new_tokens.push(Token {
                            kind: TokenType::Whitespace("\n"),
                            line: 0,
                            column: 0,
                            length: 1,
                            expansion: 0,
                        });
                        i = lb_idx + 1;
                    }
                    continue;
                }
            }
        } else if let TokenType::RightBrace = tokens[i].kind {
            if let Some(&lb_idx) = right_to_left.get(&i) {
                let has_newline = tokens[(lb_idx + 1)..i].iter().any(|t| {
                    if let TokenType::Whitespace(ws) = t.kind {
                        ws.contains('\n')
                    } else {
                        false
                    }
                });

                let has_non_ws = tokens[(lb_idx + 1)..i].iter().any(|t| {
                    !matches!(
                        t.kind,
                        TokenType::Whitespace(_) | TokenType::Comment(_) | TokenType::DocComment(_)
                    )
                });

                if !has_newline && has_non_ws {
                    let needs_newline = match new_tokens.last() {
                        Some(t) => {
                            if let TokenType::Whitespace(ws) = t.kind {
                                !ws.contains('\n')
                            } else {
                                true
                            }
                        }
                        None => true,
                    };

                    if needs_newline {
                        if let Some(t) = new_tokens.last_mut() {
                            if let TokenType::Whitespace(_) = t.kind {
                                t.kind = TokenType::Whitespace("\n");
                            } else {
                                new_tokens.push(Token {
                                    kind: TokenType::Whitespace("\n"),
                                    line: 0,
                                    column: 0,
                                    length: 1,
                                    expansion: 0,
                                });
                            }
                        }
                    }
                }
            }
        }

        new_tokens.push(tokens[i].clone());
        i += 1;
    }

    new_tokens
}

fn adjust_spacing(tokens: Vec<Token>) -> Vec<Token> {
    let off = in_off_region(&tokens);
    let mut new_tokens = Vec::with_capacity(tokens.len());
    let mut last_non_ws: Option<TokenType> = None;

    let mut next_non_ws_arr = vec![None; tokens.len()];
    let mut curr_next = None;
    for (i, token) in tokens.iter().enumerate().rev() {
        next_non_ws_arr[i] = curr_next.clone();
        if !matches!(
            token.kind,
            TokenType::Whitespace(_) | TokenType::Comment(_) | TokenType::DocComment(_)
        ) {
            curr_next = Some(token.kind.clone());
        }
    }

    for (i, mut token) in tokens.into_iter().enumerate() {
        if !matches!(
            token.kind,
            TokenType::Whitespace(_) | TokenType::Comment(_) | TokenType::DocComment(_)
        ) {
            last_non_ws = Some(token.kind.clone());
            new_tokens.push(token);
            continue;
        }
        if off[i] {
            new_tokens.push(token);
            continue;
        }

        if let TokenType::Whitespace(ref mut ws) = token.kind {
            let next_non_ws = &next_non_ws_arr[i];

            if ws.contains('\n') {
                if let Some(prev) = &last_non_ws {
                    if matches!(prev, TokenType::For | TokenType::If | TokenType::While) {
                        *ws = " ";
                    }
                }
                if let Some(next) = next_non_ws {
                    if matches!(
                        next,
                        TokenType::EqEq
                            | TokenType::NotEq
                            | TokenType::LessEq
                            | TokenType::GreaterEq
                            | TokenType::LeftAngle
                            | TokenType::RightAngle
                            | TokenType::AndAnd
                            | TokenType::OrOr
                    ) {
                        *ws = " ";
                    }
                }
            }

            if let (Some(TokenType::RightBrace), Some(TokenType::Else)) =
                (&last_non_ws, next_non_ws)
            {
                *ws = " ";
            }
            if let (Some(TokenType::Else), Some(TokenType::LeftBrace)) = (&last_non_ws, next_non_ws)
            {
                *ws = " ";
            }
        }

        new_tokens.push(token);
    }

    new_tokens
}

/// What a comment says about formatting: `Some(false)` when it starts a region that the formatter
/// keeps as it is (an OFF region), and `Some(true)` when it ends one.
fn format_switch(comment: &str) -> Option<bool> {
    if comment.contains("vx-format-begin: OFF") {
        Some(false)
    } else if comment.contains("vx-format-begin: ON") || comment.contains("vx-format-end: OFF") {
        Some(true)
    } else {
        None
    }
}

/// For each token, whether it is inside an OFF region. The comments that start and end the region
/// are not inside it.
fn in_off_region(tokens: &[Token]) -> Vec<bool> {
    let mut off = false;
    tokens
        .iter()
        .map(|t| {
            if let TokenType::Comment(c) | TokenType::DocComment(c) = t.kind {
                if let Some(on) = format_switch(c) {
                    off = !on;
                    return false;
                }
            }
            off
        })
        .collect()
}

fn emit_formatted_string(tokens: Vec<Token>, indent_spaces: usize, original_len: usize) -> String {
    let mut formatted = String::with_capacity(original_len + original_len / 10);
    let mut indent_level: isize = 0;

    fn write_indent(out: &mut String, level: isize, spaces: usize) {
        if level > 0 {
            for _ in 0..(level as usize * spaces) {
                out.push(' ');
            }
        }
    }

    let mut is_new_line = true;
    let mut format_enabled = true;
    // For each open `[`, whether its line ends after it, so its rows are indented one level.
    let mut brackets: Vec<bool> = Vec::new();

    let mut tokens = tokens.into_iter().peekable();
    while let Some(token) = tokens.next() {
        if token.kind == TokenType::Eof {
            break;
        }

        match token.kind {
            TokenType::LeftBracket => {
                if format_enabled && is_new_line {
                    write_indent(&mut formatted, indent_level, indent_spaces);
                }
                is_new_line = false;
                formatted.push('[');
                let rows_below = matches!(
                    tokens.peek().map(|t| &t.kind),
                    Some(TokenType::Whitespace(ws)) if ws.contains('\n')
                );
                if rows_below {
                    indent_level += 1;
                }
                brackets.push(rows_below);
            }
            TokenType::RightBracket => {
                if brackets.pop() == Some(true) {
                    indent_level = (indent_level - 1).max(0);
                }
                if format_enabled && is_new_line {
                    write_indent(&mut formatted, indent_level, indent_spaces);
                }
                is_new_line = false;
                formatted.push(']');
            }
            TokenType::Whitespace(ws) => {
                if !format_enabled {
                    formatted.push_str(ws);
                    if ws.contains('\n') {
                        is_new_line = true;
                    }
                } else {
                    if ws.contains('\n') {
                        let newlines = ws.chars().filter(|&c| c == '\n').count();
                        for _ in 0..newlines {
                            formatted.push('\n');
                        }
                        is_new_line = true;
                    } else {
                        if !is_new_line {
                            formatted.push_str(ws);
                        }
                    }
                }
            }
            TokenType::RightBrace => {
                indent_level -= 1;
                if indent_level < 0 {
                    indent_level = 0;
                }

                if format_enabled && is_new_line {
                    write_indent(&mut formatted, indent_level, indent_spaces);
                }
                is_new_line = false;
                formatted.push('}');
            }
            TokenType::LeftBrace => {
                if format_enabled && is_new_line {
                    write_indent(&mut formatted, indent_level, indent_spaces);
                }
                is_new_line = false;
                formatted.push('{');
                indent_level += 1;
            }
            TokenType::Comment(c) | TokenType::DocComment(c) => {
                let was_enabled = format_enabled;
                if let Some(on) = format_switch(c) {
                    format_enabled = on;
                }
                if !was_enabled && format_enabled && is_new_line {
                    // The OFF region wrote the spaces before this comment as they were. The
                    // comment gets the indentation of the code around it instead.
                    let kept = formatted.trim_end_matches([' ', '\t']).len();
                    formatted.truncate(kept);
                }
                if (was_enabled || format_enabled) && is_new_line {
                    write_indent(&mut formatted, indent_level, indent_spaces);
                }
                is_new_line = false;
                formatted.push_str(c);
            }
            other => {
                if format_enabled && is_new_line {
                    write_indent(&mut formatted, indent_level, indent_spaces);
                }
                is_new_line = false;
                use std::fmt::Write;
                write!(&mut formatted, "{}", other).unwrap();
            }
        }
    }

    // Strip trailing whitespace from all lines
    let mut final_out = String::with_capacity(formatted.len());
    let mut iter = formatted.split('\n').peekable();
    while let Some(line) = iter.next() {
        final_out.push_str(line.trim_end_matches([' ', '\t']));
        if iter.peek().is_some() {
            final_out.push('\n');
        }
    }

    final_out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_off_top_level() {
        let input = "//! vx-format: OFF\nfn   foo()   {\nlet  x=1;\n}";
        let formatted = format_file(input, 2);
        assert_eq!(formatted, input);
    }

    #[test]
    fn the_rows_of_a_multi_line_array_are_indented() {
        let input = "const T : Tensor<i64, [3]> = [\n1,\n2,\n3\n];\n\nfn main() -> i32 {\n  let a : Tensor<i64, [3]> = [\n  1, 2,\n  3\n  ];\n  let b = [ 1, 2 ];\n  return a[0] + b[1];\n}";
        let expected = "const T : Tensor<i64, [3]> = [\n  1,\n  2,\n  3\n];\n\nfn main() -> i32 {\n  let a : Tensor<i64, [3]> = [\n    1, 2,\n    3\n  ];\n  let b = [ 1, 2 ];\n  return a[0] + b[1];\n}";
        assert_eq!(format_file(input, 2), expected);
    }

    #[test]
    fn escapes_in_strings_are_kept() {
        let input =
            "fn main() -> i32 {\n  print!(\"a\\tb\\n say \\\"hi\\\" \\\\ \");\n  return 0;\n}";
        assert_eq!(format_file(input, 2), input);
    }

    #[test]
    fn a_file_that_ends_inside_a_string_is_left_as_it_is() {
        let input = "fn main() -> i32 {\n    let s = \"abc";
        assert_eq!(format_file(input, 2), input);
    }

    #[test]
    fn a_file_with_a_hash_in_an_mlir_block_is_formatted() {
        // MLIR names the first result of `%r:2` as `%r#0`. The lexer reads `#` as unknown.
        let input = "fn double_and_carry(a : i32) -> i32 {\nreturn mlir!( inputs : (%a = a : i32), returns : i32, dialects : [\"arith\"]) {\n%r:2 = arith.addui_extended %a, %a : i32, i1\nmacro.yield %r#0 : i32\n};\n}\n\nfn main() -> i32 {\nlet x = double_and_carry(7);\nreturn x;\n}\n";
        let expected = "fn double_and_carry(a : i32) -> i32 {\n  return mlir!( inputs : (%a = a : i32), returns : i32, dialects : [\"arith\"]) {\n    %r:2 = arith.addui_extended %a, %a : i32, i1\n    macro.yield %r#0 : i32\n  };\n}\n\nfn main() -> i32 {\n  let x = double_and_carry(7);\n  return x;\n}\n";
        assert_eq!(format_file(input, 2), expected);
        assert_eq!(unformattable_position(input), None);
    }

    #[test]
    fn a_hash_outside_an_mlir_block_leaves_the_file_as_it_is() {
        // The `#` after the block's `}` and the `#` in the arguments are not in the block.
        let after_block = "fn f() -> i32 {\nreturn mlir!(inputs : ()) {\n%r = op\n} # 1;\n}\n";
        assert_eq!(format_file(after_block, 2), after_block);
        assert_eq!(unformattable_position(after_block), Some((4, 3)));
        let in_arguments = "fn f() -> i32 {\nreturn mlir!(inputs : #) {\n%r = op\n};\n}\n";
        assert_eq!(format_file(in_arguments, 2), in_arguments);
        assert_eq!(unformattable_position(in_arguments), Some((2, 23)));
    }

    #[test]
    fn a_short_block_with_a_comment_stays_on_several_lines() {
        let input = "fn main() -> i32 {\n  let mut x = 1;\n  unsafe {\n    // set x\n    x = 2;\n  }\n  return x;\n}";
        assert_eq!(format_file(input, 2), input);
    }

    #[test]
    fn test_format_off_block() {
        let input = "fn foo() {\n// vx-format-begin: OFF\n      let   x = 1;\n// vx-format-end: OFF\nlet y = 2;\n}";
        let expected = "fn foo() {\n  // vx-format-begin: OFF\n      let   x = 1;\n  // vx-format-end: OFF\n  let y = 2;\n}";
        let formatted = format_file(input, 2);
        assert_eq!(formatted, expected);
    }

    #[test]
    fn test_format_off_keeps_its_blocks_and_lines() {
        // Outside the region, each of these lines would change.
        let input = "fn main() -> i32 {\n  let mut x = 1;\n  // vx-format-begin: OFF\n  unsafe {\n    x = 2;\n  }\n  if x > 0 { x = 3; }\n  if x > 0{\n    x = 4;\n  }\n  let b = x\n    == 3;\n  // vx-format-end: OFF\n  return x;\n}";
        assert_eq!(format_file(input, 2), input);
    }

    #[test]
    fn test_format_off_end_marker_takes_the_indentation_of_the_code() {
        let input = "fn foo() {\n  // vx-format-begin: OFF\n  let   x = 1;\n      // vx-format-end: OFF\n  let y = 2;\n}";
        let expected = "fn foo() {\n  // vx-format-begin: OFF\n  let   x = 1;\n  // vx-format-end: OFF\n  let y = 2;\n}";
        let formatted = format_file(input, 2);
        assert_eq!(formatted, expected);
        assert_eq!(format_file(&formatted, 2), expected);
    }

    #[test]
    fn test_format_newline_stripping() {
        let input = "for \n i in 0..10 {\n  if sum_idx\n == 0 { a = 1; }\n}";
        let expected = "for i in 0..10 {\n  if sum_idx == 0 {\n    a = 1;\n  }\n}";
        let formatted = format_file(input, 2);
        assert_eq!(formatted, expected);
    }

    #[test]
    fn test_format_while_loop() {
        let input = "while \n keep_going { step(); }";
        let expected = "while keep_going {\n  step();\n}";
        let formatted = format_file(input, 2);
        assert_eq!(formatted, expected);
        assert_eq!(format_file(&formatted, 2), formatted);
    }

    #[test]
    fn test_format_else_single_line_expansion() {
        let input = "if a > 0 { x = 1; } else {\n  x = 0;\n}";
        let expected = "if a > 0 {\n  x = 1;\n} else {\n  x = 0;\n}";
        let formatted = format_file(input, 2);
        assert_eq!(formatted, expected);
    }

    #[test]
    fn test_format_dangling_else() {
        let input = "if a > 0 {\n  x = 1;\n}\n else {\n  x = 0;\n}";
        let expected = "if a > 0 {\n  x = 1;\n} else {\n  x = 0;\n}";
        let formatted = format_file(input, 2);
        assert_eq!(formatted, expected);
    }

    #[test]
    fn the_indentation_of_the_input_does_not_change_which_unsafe_blocks_go_on_one_line() {
        // Each program is already formatted. A joined `unsafe` block makes a line of 79
        // characters. A block on three lines would make a line of 80 or 81 characters if joined.
        let programs = [
            // Indented inside two `{`.
            "fn decode(tokenizer_ptr : *mut i8, token : i32, next : i32) -> i32 {\n  if token > 0 {\n    let piece : *mut i8 = unsafe {\n      vx_decode_token(tokenizer_ptr, token, next)\n    };\n  }\n  return 0;\n}",
            // Indented inside a `{` and a multi-line array.
            "fn main() -> i32 {\n  let a : Tensor<i64, [2]> = [\n    unsafe { read_the_first_value_that_the_pointer_points_to_in_memory(p, q) },\n    2\n  ];\n  return 0;\n}",
            "fn main() -> i32 {\n  let a : Tensor<i64, [2]> = [\n    unsafe {\n      read_the_second_value_that_the_pointer_points_to_in_memory(p, q)\n    },\n    2\n  ];\n  return 0;\n}",
            // A line that starts with `}` is one level less indented than the line above it.
            "fn pick(k : i32, p : *mut i8) -> i32 {\n  match k {\n    0 => {\n      return 1;\n    }, _ => unsafe { write_the_value_that_the_pointer_points_to_in_memory(p) },\n  }\n  return 0;\n}",
        ];
        for program in programs {
            assert_eq!(format_file(program, 2), program);
            for indentation in ["", "          "] {
                let reindented: Vec<String> = program
                    .lines()
                    .map(|line| format!("{indentation}{}", line.trim_start()))
                    .collect();
                assert_eq!(
                    format_file(&reindented.join("\n"), 2),
                    program,
                    "input indented with {} spaces",
                    indentation.len()
                );
            }
        }
    }
}
