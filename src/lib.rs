//===- lib.rs - Vx Compiler ------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is the primary library entry point for the Vx compiler crate.
// It exports all public modules, encompassing the lexer, parser, semantic analyzer,
// borrow checker, and the MLIR code generation backend, allowing the compiler to
// be embedded or tested modularly.
//
//===----------------------------------------------------------------------===//

// mimalloc is faster than the system allocator for the many small allocations of a compile. It is
// here and not in `main.rs`, so every program that uses this library gets it, `intern_bench` too.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub mod api_diff;
pub mod arch;
pub mod bit_vec;
pub mod borrow;
pub mod bytecode;
pub mod codegen;
pub mod config;
pub mod decline;
pub mod diagnostic;
pub mod diagnostics_json;
pub mod driver;
pub mod error;
pub mod formatter;
pub mod gid;
pub mod hash;
pub mod hir;
pub mod ide;
pub mod intern_mode;
pub mod jit;
pub mod layout;
pub mod lexer;
pub mod metadata;
pub mod mlir_ty;
pub mod module_loader;
pub mod name_clashes;
pub mod parallel_architecture_verifier;
pub mod parser;
pub mod pipeline;
pub mod plugin;
pub mod registry;
pub mod report;
pub mod resolver;
pub mod session;
pub mod suggest;
pub mod symbol;
pub mod syntax;
pub mod syntax_printer;
pub mod units;

/// Convenience API for parsing a string representation of a module into an VxModule (AST).
/// Useful for unit testing and interactive REPLs.
pub fn parse_module(source: &str) -> Result<syntax::VxModule, crate::error::Error> {
    let mut lexer = lexer::Lexer::new(source);
    let tokens = lexer.tokenize();
    let mut parser = parser::Parser::new(&tokens, source);
    parser
        .parse()
        .map_err(|e| crate::error::Error(e.format(source, None)))
}
