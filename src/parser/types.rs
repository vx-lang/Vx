//===- types.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Parser for Vx type signatures, including generic arguments, memory spaces, and topologies.
//
//===----------------------------------------------------------------------===//

use super::*;

/// What to say when a `Tensor` is spelled without its shape. Each replacement is one of the
/// meanings the dims-less spelling used to carry (Vx#399).
/// Where a constant generic argument stops parsing. Above the comparison level, so the
/// closing `>` of the argument list stays a bracket instead of being read as greater-than.
const CONST_ARG_PRECEDENCE: u8 = 50;

const DIMS_REQUIRED: &str = "Tensor needs its shape: write `Tensor<f32, [2, 3]>` for a shape \
     known at compile time, `Tensor<f32, []>` for a scalar, or `Tensor<f32, [?, ?]>` for one \
     whose extents are run-time values";

/// Parse a type from its source spelling. Expression-position generic arguments are
/// re-serialized into the call name (`Option<*mut i8>`), so reading them back needs the real
/// type parser rather than a table of scalar names (Vx#415).
pub fn parse_type_text(text: &str) -> Option<Type> {
    let mut lexer = crate::lexer::Lexer::new(text);
    let tokens = lexer.tokenize();
    let mut parser = Parser::new(&tokens, text);
    let ty = parser.parse_type().ok()?;
    parser.check(&TokenType::Eof).then_some(ty)
}

/// Whether `name` is a built-in type: `void`, a scalar, or a name `parse_named_type` reads as
/// built in. A struct, enum or trait with such a name could never be used.
pub(crate) fn is_builtin_type_name(name: &str) -> bool {
    matches!(name, "void" | "Tensor" | "DynTensor") || name.parse::<ElementType>().is_ok()
}

impl<'a> Parser<'a> {
    /// The `n` of `?n`, a name right after the `?` with no space.
    fn parse_extent_name(
        &mut self,
        question: &Token<'a>,
    ) -> ParseResult<'a, Option<crate::symbol::Symbol>> {
        let next = self.peek();
        let TokenType::Identifier(name) = &next.kind else {
            return Ok(None);
        };
        if next.line != question.line || next.column != question.column + question.length {
            return Ok(None);
        }
        if !self.extent_names_allowed {
            return Err(self.error_at(
                next,
                &format!(
                    "`?{name}` gives a run-time extent a name, and only the type of a parameter \
                     of a function with a body can do that"
                ),
            ));
        }
        self.advance();
        Ok(Some(crate::symbol::Symbol::from(name.to_string().as_str())))
    }

    pub(crate) fn parse_topology(&mut self) -> ParseResult<'a, Topology> {
        let topology = self.parse_topology_or_any()?;
        if topology == Topology::Custom(crate::syntax::ANY_TOPOLOGY.into(), None) {
            return Err(self.error(
                "`Topology::Any` can only follow `on` in a function signature, where it means \
                 that the function runs where it is called",
            ));
        }
        Ok(topology)
    }

    /// `parse_topology`, but `Topology::Any` is allowed. Only the `on` clause of a function
    /// gives it a meaning.
    pub(crate) fn parse_topology_or_any(&mut self) -> ParseResult<'a, Topology> {
        self.consume(&TokenType::Topology, "Expected 'Topology'")?;
        self.consume(&TokenType::DoubleColon, "Expected '::' after 'Topology'")?;
        let ident = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            _ => return Err(self.error("Expected hardware identifier after Topology::")),
        };
        match TopologyKind::from_name(ident.as_ref()) {
            TopologyKind::CPU => Ok(Topology::CPU),
            TopologyKind::Current => Ok(Topology::Current),
            TopologyKind::NPU => {
                if self.match_token(&TokenType::LeftBracket) {
                    let mut expr = self.parse_expr()?;
                    super::expr::stamp_dim_literals(&mut expr);
                    self.consume(&TokenType::RightBracket, "Expected ']'")?;
                    // If the expression is a range like 0..4, convert to Slice
                    if let Expr::Range(RangeExpr { start, end, .. }) = expr {
                        Ok(Topology::Slice(
                            Box::new(Topology::NPU(start.clone())),
                            start,
                            end,
                        ))
                    } else {
                        Ok(Topology::NPU(Box::new(expr)))
                    }
                } else {
                    Err(self.error("Expected index for NPU"))
                }
            }
            TopologyKind::AccCore => {
                if self.match_token(&TokenType::LeftBracket) {
                    let mut expr = self.parse_expr()?;
                    super::expr::stamp_dim_literals(&mut expr);
                    self.consume(&TokenType::RightBracket, "Expected ']'")?;
                    Ok(Topology::AccCore(Box::new(expr)))
                } else {
                    Err(self.error("Expected index for AccCore"))
                }
            }
            TopologyKind::AMX => Ok(Topology::AMX),
            TopologyKind::ANE => Ok(Topology::ANE),
            TopologyKind::GPU => {
                // The index is optional, unlike NPU's: bare `Topology::GPU` predates
                // multi-device support and means device 0, which is what every program
                // written against it meant.
                if self.match_token(&TokenType::LeftBracket) {
                    let mut expr = self.parse_expr()?;
                    super::expr::stamp_dim_literals(&mut expr);
                    self.consume(&TokenType::RightBracket, "Expected ']'")?;
                    if let Expr::Range(RangeExpr { start, end, .. }) = expr {
                        Ok(Topology::Slice(
                            Box::new(Topology::GPU(start.clone())),
                            start,
                            end,
                        ))
                    } else {
                        Ok(Topology::GPU(Box::new(expr)))
                    }
                } else {
                    Ok(Topology::gpu(0))
                }
            }
            TopologyKind::CpuAvx512 => Ok(Topology::CpuAvx512),
            TopologyKind::CpuNeon => Ok(Topology::CpuNeon),
            // Any other identifier is a user-defined topology; its descriptor is resolved later
            // from the AST-carried declarations (`Program.topologies`, indexed by
            // `GlobalAstEnv`). Because the topology set is open, an unknown built-in typo is
            // indistinguishable from a custom name here. An index picks one device of a
            // topology with `count:`, and the checker compares it with the count.
            TopologyKind::Custom(name) => {
                if !self.match_token(&TokenType::LeftBracket) {
                    return Ok(Topology::Custom(name, None));
                }
                if name.as_ref() == crate::syntax::ANY_TOPOLOGY {
                    return Err(self.error(
                        "`Topology::Any` is not a device, so it takes no index in `[...]`",
                    ));
                }
                let mut expr = self.parse_expr()?;
                super::expr::stamp_dim_literals(&mut expr);
                self.consume(&TokenType::RightBracket, "Expected ']'")?;
                if let Expr::Range(RangeExpr { start, end, .. }) = expr {
                    Ok(Topology::Slice(
                        Box::new(Topology::Custom(name, Some(start.clone()))),
                        start,
                        end,
                    ))
                } else {
                    Ok(Topology::Custom(name, Some(Box::new(expr))))
                }
            }
            TopologyKind::Slice => unreachable!("from_name never returns Slice"),
        }
    }

    /// Parse a topology in an operand position (a `Reachable<A, B>` argument): either a
    /// `Topology::X` reference or a bare identifier naming a topology variable.
    pub(crate) fn parse_topology_operand(&mut self) -> ParseResult<'a, Topology> {
        if self.check(&TokenType::Topology) {
            self.parse_topology()
        } else {
            let n = self.expect_identifier("Expected a topology name in Reachable<A, B>")?;
            Ok(Topology::Custom(n.into(), None))
        }
    }

    /// `aligned(N)` in a tensor type, with N a power of two.
    fn parse_tensor_alignment(&mut self) -> ParseResult<'a, u64> {
        match &self.advance().kind {
            TokenType::Identifier(s) if *s == "aligned" => {}
            other => {
                return Err(self.error(&format!(
                    "Expected `aligned(N)` after the placement of a tensor type, got {:?}",
                    other
                )))
            }
        }
        self.consume(&TokenType::LeftParen, "Expected '(' after `aligned`")?;
        let n = match &self.advance().kind {
            TokenType::Number(s) => s.parse::<u64>().ok(),
            _ => None,
        };
        let Some(n) = n.filter(|n| n.is_power_of_two()) else {
            return Err(self.error("`aligned(N)` needs N to be a power of two, such as 1024"));
        };
        self.consume(&TokenType::RightParen, "Expected ')' after the alignment")?;
        Ok(n)
    }

    pub(crate) fn parse_memory_space(&mut self) -> ParseResult<'a, MemorySpace> {
        self.consume(&TokenType::Memory, "Expected 'Memory'")?;
        self.consume(&TokenType::DoubleColon, "Expected '::' after 'Memory'")?;
        let ident = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            _ => return Err(self.error("Expected memory identifier after Memory::")),
        };
        // Built-in names map to their variants; any other identifier is a user-defined space
        // (the set is open, like topologies). Single source of truth: `MemorySpace::from_name`.
        Ok(MemorySpace::from_name(&ident))
    }

    /// Where a value lives, written either way round: `Topology::GPU` or `Memory::GPU_HBM`.
    ///
    /// Both name one location, and which one the source picked is not part of the type -- the
    /// unwritten projection is derived, here from the built-in tables and then corrected in name
    /// resolution, where a declared topology's `memory:` is finally in scope.
    pub(crate) fn parse_placement(&mut self) -> ParseResult<'a, Placement> {
        if self.check(&TokenType::Topology) {
            Ok(Placement::on(self.parse_topology()?))
        } else if self.check(&TokenType::Memory) {
            Ok(Placement::at(self.parse_memory_space()?))
        } else {
            Err(self.error(
                "Expected a placement -- `Topology::X` for the device or `Memory::X` for the \
                 space it holds",
            ))
        }
    }

    /// Parse the allocation class of a tensor: `Storage::Stack` or `Storage::Heap`. `Storage::Auto`
    /// is the absence of a choice and lets the compiler decide.
    pub(crate) fn parse_storage(&mut self) -> ParseResult<'a, Storage> {
        self.consume(&TokenType::Storage, "Expected 'Storage'")?;
        self.consume(&TokenType::DoubleColon, "Expected '::' after 'Storage'")?;
        let ident = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            _ => return Err(self.error("Expected storage class after Storage::")),
        };
        match ident.as_str() {
            "Auto" => Ok(Storage::Auto),
            "Stack" => Ok(Storage::Stack),
            "Heap" => Ok(Storage::Heap),
            other => Err(self.error(&format!("Unknown storage class `Storage::{other}`"))),
        }
    }

    /// A function's return type: any type, or `!` for a function that never returns.
    pub(crate) fn parse_return_type(&mut self) -> ParseResult<'a, Type> {
        if self.match_token(&TokenType::Bang) {
            return Ok(crate::syntax::never_ty());
        }
        self.parse_type()
    }

    pub(crate) fn parse_type(&mut self) -> ParseResult<'a, Type> {
        // `&&T` is a reference to a reference; the lexer made the two `&`s one token.
        if self.match_token(&TokenType::AndAnd) {
            let is_mut = self.match_token(&TokenType::Mut);
            let inner = self.parse_type()?;
            let reference = |inner: Type, is_mut: bool| Type::Borrow {
                inner: Box::new(inner),
                mem_space: None,
                is_mut,
                region_id: crate::syntax::REGION_UNSET as usize,
            };
            return Ok(reference(reference(inner, is_mut), false));
        }
        if self.match_token(&TokenType::Ampersand) {
            let is_mut = self.match_token(&TokenType::Mut);
            let inner = self.parse_type()?;
            Ok(Type::Borrow {
                inner: Box::new(inner),
                mem_space: None,
                is_mut,
                // Not yet bound to a scope depth — the borrow checker assigns the real region during
                // checking. Reserved sentinel, never a real depth (#267).
                region_id: crate::syntax::REGION_UNSET as usize,
            })
        } else if self.match_token(&TokenType::Star) {
            let is_mut = if self.check(&TokenType::Mut) {
                self.advance();
                true
            } else if self.check(&TokenType::Identifier("const")) {
                self.advance();
                false
            } else {
                return Err(self.error("Expected 'mut' or 'const' after '*'"));
            };
            let inner = self.parse_type()?;
            // `*mut f32 in Memory::GPU_HBM` points into device memory. A bare pointer points into
            // host memory, and so does one that says so: the two spellings are one type.
            let place = if self.match_token(&TokenType::In) {
                let p = self.parse_placement()?;
                (p.space != MemorySpace::CPUDRAM).then_some(p)
            } else {
                None
            };
            Ok(Type::Pointer(Box::new(inner), place, is_mut))
        } else if self.match_token(&TokenType::LeftParen) {
            // `(A, B)`, a tuple, or `(A)`, a type in brackets.
            let mut elems = vec![self.parse_type()?];
            let mut is_tuple = false;
            while self.match_token(&TokenType::Comma) {
                is_tuple = true;
                if self.check(&TokenType::RightParen) {
                    break;
                }
                elems.push(self.parse_type()?);
            }
            self.consume(&TokenType::RightParen, "Expected ')' after a tuple type")?;
            if !is_tuple {
                return Ok(elems.pop().expect("one element"));
            }
            let name = self.tuple_struct(elems.len())?;
            Ok(Type::GenericInstance(
                Box::new(Type::Struct(name.into(), None)),
                elems,
            ))
        } else if self.match_token(&TokenType::Ref) {
            self.consume(&TokenType::LeftAngle, "Expected '<'")?;
            let inner = self.parse_type()?;
            self.consume(&TokenType::Comma, "Expected ','")?;
            let mem = self.parse_memory_space()?;
            self.consume(&TokenType::RightAngle, "Expected '>'")?;
            Ok(Type::Ref(Box::new(inner), mem))
        } else if self.match_token(&TokenType::Verified) {
            self.consume(&TokenType::LeftAngle, "Expected '<'")?;
            let inner = self.parse_type()?;
            self.consume(&TokenType::RightAngle, "Expected '>'")?;
            Ok(Type::Verified(Box::new(inner)))
        } else if self.match_token(&TokenType::Distinct) {
            self.consume(&TokenType::LeftAngle, "Expected '<'")?;
            let inner = self.parse_type()?;
            self.consume(&TokenType::RightAngle, "Expected '>'")?;
            Ok(Type::Distinct(Box::new(inner)))
        } else if self.match_token(&TokenType::DisjointRanges) {
            self.consume(&TokenType::LeftAngle, "Expected '<'")?;
            let inner = self.parse_type()?;
            self.consume(&TokenType::RightAngle, "Expected '>'")?;
            Ok(Type::DisjointRanges(Box::new(inner)))
        } else if self.match_token(&TokenType::Pinned) {
            self.consume(&TokenType::LeftAngle, "Expected '<'")?;
            let inner = self.parse_type()?;
            self.consume(&TokenType::Comma, "Expected ','")?;
            let top = self.parse_topology()?;
            self.consume(&TokenType::RightAngle, "Expected '>'")?;
            Ok(Type::Pinned(Box::new(inner), top))
        } else if self.check(&TokenType::Topology) && self.peek_n(1).kind != TokenType::DoubleColon
        {
            // A bare `Topology` in type position (e.g. `Vec<Topology>`, `let t: Topology`)
            // is the runtime topology-value type: an i32 discriminant, i.e. the stable
            // `arch::topology_dispatch_id`. Placement annotations like
            // `Pinned<T, Topology::GPU>` are parsed via `parse_topology` (above), so a
            // bare `Topology` keyword here is always the value type.
            self.advance();
            Ok(Type::Scalar(ElementType::I32))
        } else if self.match_token(&TokenType::LeftAngle) {
            let n = match &self.advance().kind {
                // The spellings of any other literal: `<0x4 x f32>`, but no type suffix.
                TokenType::Number(s) => match crate::parser::expr::infer_number_literal(s) {
                    Ok((text, None)) => text.parse::<usize>().ok(),
                    _ => None,
                }
                .ok_or_else(|| self.error("Expected integer for SIMD size"))?,
                _ => return Err(self.error("Expected number after '<' in SIMD type")),
            };
            match &self.advance().kind {
                TokenType::Identifier(s) if *s == "x" => {}
                _ => return Err(self.error("Expected 'x' after size in SIMD type")),
            }
            let el_ty_ident = match &self.advance().kind {
                TokenType::Identifier(s) => *s,
                _ => return Err(self.error("Expected element type after 'x' in SIMD type")),
            };
            let el_ty = std::str::FromStr::from_str(el_ty_ident)
                .map_err(|_| self.error(&format!("Unknown SIMD element type {}", el_ty_ident)))?;
            self.consume(
                &TokenType::RightAngle,
                "Expected '>' after SIMD element type",
            )?;
            // A power of two in the first cut. `<3 x f32>` is not merely unusual: LLVM gives it a
            // store size of 16, where lane-count times element size says 12, so admitting it would
            // put a following struct field at an offset the datalayout disagrees with.
            if !n.is_power_of_two() {
                return Err(self.error(&format!(
                    "Expected a power of two for the lane count of a vector type, found {n}"
                )));
            }
            Ok(Type::Simd(el_ty, n))
        } else if self.check(&TokenType::Fn)
            || (self.check(&TokenType::Unsafe) && matches!(self.peek_n(1).kind, TokenType::Fn))
        {
            // `unsafe fn(..) -> R`: a call through it needs an unsafe block, as a call of an
            // `unsafe fn` or a C function does.
            let unsafe_fn = self.match_token(&TokenType::Unsafe);
            self.consume(&TokenType::Fn, "Expected 'fn'")?;
            self.consume(&TokenType::LeftParen, "Expected '(' after 'fn'")?;
            let mut params = Vec::new();
            while !self.check(&TokenType::RightParen) && !self.check(&TokenType::Eof) {
                params.push(self.parse_type()?);
                if !self.match_token(&TokenType::Comma) {
                    break;
                }
            }
            self.consume(
                &TokenType::RightParen,
                "Expected ')' after function parameters",
            )?;
            self.consume(&TokenType::Arrow, "Expected '->' after function parameters")?;
            let ret = self.parse_type()?;
            Ok(Type::Function(params, Box::new(ret), unsafe_fn))
        } else if self.match_token(&TokenType::OrOr) {
            self.consume(&TokenType::Arrow, "Expected '->' after closure parameters")?;
            let ret = self.parse_type()?;
            Ok(Type::Closure(Vec::new(), Box::new(ret)))
        } else if self.match_token(&TokenType::Pipe) {
            let mut params = Vec::new();
            if !self.check(&TokenType::Pipe) {
                while !self.check(&TokenType::Pipe) && !self.check(&TokenType::Eof) {
                    params.push(self.parse_type()?);
                    if !self.match_token(&TokenType::Comma) {
                        break;
                    }
                }
            }
            self.consume(
                &TokenType::Pipe,
                "Expected '|' after closure type parameters",
            )?;
            self.consume(&TokenType::Arrow, "Expected '->' after closure parameters")?;
            let ret = self.parse_type()?;
            Ok(Type::Closure(params, Box::new(ret)))
        } else {
            if let TokenType::Identifier(s) = &self.peek().kind {
                if self.generic_params.iter().any(|p| p == *s) {
                    let mut s = s.to_string();
                    self.advance();
                    // `I::Item`, an associated type of the parameter. A type variable of its
                    // own, bound when the instantiation says what `I` is.
                    if self.match_token(&TokenType::DoubleColon) {
                        let assoc = self.expect_identifier("Expected an associated type name")?;
                        s = format!("{s}::{assoc}");
                    }
                    return Ok(Type::Generic(s.into(), None));
                }
            }

            self.parse_named_type()
        }
    }

    /// Parse one constant argument of a generic instantiation, such as the `N - 1` in
    /// `countdown<N - 1>()`.
    ///
    /// Stops above the comparisons so the closing `>` stays a bracket rather than becoming
    /// a greater-than. That leaves arithmetic and the bitwise operators, which is what an
    /// argument in this position is for.
    fn parse_const_arg_expr(&mut self) -> ParseResult<'a, Expr> {
        self.parse_binary_expr(CONST_ARG_PRECEDENCE)
    }

    pub(crate) fn parse_generic_type_args(&mut self) -> ParseResult<'a, Vec<Type>> {
        let mut type_args = Vec::new();
        while !self.check(&TokenType::RightAngle) && !self.check(&TokenType::Eof) {
            let is_expr = match &self.peek().kind {
                TokenType::Number(_) | TokenType::StringLiteral(_) => true,
                TokenType::Identifier(s) if *s == "true" || *s == "false" => true,
                _ => false,
            };

            if is_expr {
                let expr = self.parse_const_arg_expr()?;
                type_args.push(Type::Const(crate::syntax::ConstArg::new(expr)));
            } else {
                // A name parses as a type, so `N - 1` reads as the type `N` and leaves the
                // rest behind. What tells them apart is what follows: a type argument ends
                // at a comma or the closing angle, anything else means this was the start
                // of an expression.
                let saved_pos = self.pos;
                let parsed_type = self.parse_type().ok().filter(|_| {
                    self.check(&TokenType::Comma) || self.check(&TokenType::RightAngle)
                });
                match parsed_type {
                    Some(ty) => type_args.push(ty),
                    None => {
                        self.pos = saved_pos;
                        match self.parse_const_arg_expr() {
                            Ok(expr) => {
                                type_args.push(Type::Const(crate::syntax::ConstArg::new(expr)))
                            }
                            Err(_) => {
                                return Err(self.error(
                                    "Expected type or constant expression in generic arguments",
                                ))
                            }
                        }
                    }
                }
            }

            if !self.match_token(&TokenType::Comma) {
                break;
            }
        }
        self.consume(
            &TokenType::RightAngle,
            "Expected '>' after generic type arguments",
        )?;
        Ok(type_args)
    }

    pub(crate) fn parse_named_type(&mut self) -> ParseResult<'a, Type> {
        if self.check(&TokenType::Impl) {
            // Name the trait the user wrote, so the example matches their code.
            let trait_name = match &self.peek_n(1).kind {
                TokenType::Identifier(name) => name.to_string(),
                _ => "Trait".to_string(),
            };
            return Err(self.error(&format!(
                "Vx has no `impl Trait` type yet. In a parameter, write a generic parameter \
                 instead, as in `fn show<T : {trait_name}>(g : &T)`"
            )));
        }
        let ident = match &self.advance().kind {
            TokenType::Identifier(s) => s.to_string(),
            _ => return Err(self.error("Expected type identifier")),
        };
        // `Self::Item` stays a path, and the impl binds it later.
        if ident == "Self" && !self.check(&TokenType::DoubleColon) {
            if let Some(target) = &self.impl_self {
                return Ok(target.clone());
            }
        }

        // Qualified nominal path: `Mod::Sub::Name`. The leading segments name the *defining* module
        // and the leaf is the type; name resolution (`resolve_names`, #194) splits it back and
        // attaches the defining module's GID. Builtins (`Tensor`, scalars) are never qualified, so
        // only take this branch when a `::` actually follows the first segment. The full `::`-joined
        // path is kept as the nominal's name Symbol so the AST shape is unchanged.
        if self.check(&TokenType::DoubleColon) {
            let mut segments = vec![ident];
            while self.match_token(&TokenType::DoubleColon) {
                segments
                    .push(self.expect_identifier("Expected identifier after '::' in type path")?);
            }
            // `Self::Item` is a trait's associated type, not a path to a declared one. It is a
            // type variable the impl binds, so it is parsed as one and substituted away with
            // the trait's other parameters before name resolution runs.
            if segments.len() == 2 && segments[0] == "Self" {
                return Ok(Type::Generic(
                    crate::symbol::Symbol::from(segments.join("::").as_ref()),
                    None,
                ));
            }
            let base_type = Type::Struct(
                crate::symbol::Symbol::from(segments.join("::").as_ref()),
                None,
            );
            if self.match_token(&TokenType::LeftAngle) {
                let type_args = self.parse_generic_type_args()?;
                return Ok(Type::GenericInstance(Box::new(base_type), type_args));
            }
            return Ok(base_type);
        }

        // A new built-in name here also goes in `is_builtin_type_name`.
        match ident.as_ref() {
            "Tensor" => {
                if !matches!(&self.peek().kind, TokenType::LeftAngle) {
                    return Err(self.error(DIMS_REQUIRED));
                }
                {
                    self.advance(); // consume '<'
                    let ty_ident = match self.advance().kind.clone() {
                        TokenType::Identifier(s) => s,
                        _ => return Err(self.error("Expected element type after '<'")),
                    };
                    let el_ty = if let Ok(parsed_ty) = std::str::FromStr::from_str(ty_ident) {
                        parsed_ty
                    } else if self.generic_params.iter().any(|p| p.as_str() == ty_ident) {
                        ElementType::Generic(ty_ident.into())
                    } else {
                        return Err(self.error(&format!("Unknown element type {}", ty_ident)));
                    };
                    let mut dims = Vec::new();
                    // `Tensor<f32, []>` is rank 0 and states its shape; `Tensor<f32>` states
                    // nothing. Both end with an empty `dims`, so the list has to be tracked.
                    let mut saw_dims_list = false;
                    if self.match_token(&TokenType::Comma) {
                        if self.match_token(&TokenType::LeftBracket) {
                            saw_dims_list = true;
                            while !self.check(&TokenType::RightBracket)
                                && !self.check(&TokenType::Eof)
                            {
                                let question = self.peek();
                                if self.match_token(&TokenType::Question) {
                                    dims.push(Dim::Dyn(self.parse_extent_name(question)?));
                                } else {
                                    let mut dim = self.parse_expr()?;
                                    super::expr::stamp_dim_literals(&mut dim);
                                    dims.push(Dim::Static(dim));
                                }
                                if !self.match_token(&TokenType::Comma) {
                                    break;
                                }
                            }
                            self.consume(
                                &TokenType::RightBracket,
                                "Expected ']' after Tensor dimensions",
                            )?;
                        } else {
                            return Err(self.error("Expected '[' for Tensor dimensions"));
                        }
                    }

                    let mut top = None;
                    let mut storage = Storage::Auto;
                    // Each qualifier is stated once. A second one would make a type whose
                    // meaning depends on the order of the list, so it is refused.
                    let mut saw_placement = false;
                    let mut saw_storage = false;
                    loop {
                        if !self.match_token(&TokenType::Comma) {
                            break;
                        }
                        if self.check(&TokenType::Storage) {
                            if saw_storage {
                                return Err(self.error(
                                    "a tensor type states `Storage::` once; the type already \
                                     has a storage",
                                ));
                            }
                            saw_storage = true;
                            storage = self.parse_storage()?;
                        } else if self.check(&TokenType::Topology) || self.check(&TokenType::Memory)
                        {
                            if saw_placement {
                                return Err(self.error(
                                    "a tensor type states where it lives once; the type \
                                     already has a placement",
                                ));
                            }
                            saw_placement = true;
                            let mut p = self.parse_placement()?;
                            if self.check(&TokenType::Comma)
                                && self.peek_n(1).kind == TokenType::Identifier("aligned")
                            {
                                self.advance();
                                p.alignment = Some(self.parse_tensor_alignment()?);
                            }
                            top = Some(p);
                        } else {
                            return Err(self.error(
                                "Expected a tensor qualifier: `Memory::X`, `Topology::X`, \
                                 `aligned(N)`, or `Storage::Stack`",
                            ));
                        }
                    }

                    self.consume(
                        &TokenType::RightAngle,
                        "Expected '>' after Tensor parameters",
                    )?;
                    // A `Tensor` carries its shape. The dims-less spelling used to mean four
                    // unrelated things at once -- an erased static shape, a run-time shape, a
                    // scalar, and an error placeholder -- and the two compilers read it two
                    // different ways (Vx#399, Vx#409).
                    if !saw_dims_list {
                        return Err(self.error(DIMS_REQUIRED));
                    }
                    // A stack buffer has a size the compiler knows.
                    if storage == Storage::Stack && dims.iter().any(|d| matches!(d, Dim::Dyn(_))) {
                        return Err(self.error(
                            "A `Storage::Stack` tensor needs a shape the compiler knows, \
                             so no dimension can be `?`",
                        ));
                    }
                    Ok(Type::Tensor(el_ty, dims, top, storage))
                }
            }
            // The old spelling of a rank-2 tensor with run-time extents. Refused with the
            // replacement written out rather than aliased: rank is part of the type, and this
            // name never stated one.
            "DynTensor" => {
                let mut el = String::from("T");
                if self.match_token(&TokenType::LeftAngle) {
                    if let TokenType::Identifier(s) = &self.peek().kind {
                        el = s.to_string();
                    }
                }
                Err(self.error(&format!(
                    "`DynTensor<{el}>` is spelled `Tensor<{el}, [?, ?]>`; state the rank"
                )))
            }
            _ => {
                if let Ok(el_ty) = std::str::FromStr::from_str(&ident) {
                    return Ok(Type::Scalar(el_ty));
                }

                // Check for GenericInstance like Config<f32>
                let base_type = Type::Struct(crate::symbol::Symbol::from(ident.as_ref()), None);
                if self.match_token(&TokenType::LeftAngle) {
                    let type_args = self.parse_generic_type_args()?;
                    Ok(Type::GenericInstance(Box::new(base_type), type_args))
                } else {
                    Ok(base_type)
                }
            }
        }
    }
}
