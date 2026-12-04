//===- call_effects.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! Call effects from declarations, shared by contract checking and parallel analysis.

use crate::symbol::Symbol;
use crate::syntax::decl::Function;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CallEffect {
    pub may_write_memory: bool,
    /// Known to return the same value for identical, lane-uniform arguments.
    /// A no-write contract alone does not establish this.
    pub uniform_for_uniform_args: bool,
}

impl CallEffect {
    const UNKNOWN: Self = Self {
        may_write_memory: true,
        uniform_for_uniform_args: false,
    };
}

/// Read signatures only. Each function's body is checked independently against its contract.
pub(crate) struct CallEffects {
    no_writes: HashSet<Symbol>,
}

impl CallEffects {
    pub fn from_functions<'a>(functions: impl Iterator<Item = (&'a Symbol, &'a Function)>) -> Self {
        Self {
            no_writes: functions
                .filter(|(_, function)| super::atomic_contracts::writes_nothing(function))
                .map(|(name, _)| name.clone())
                .collect(),
        }
    }

    /// `name` is the resolved callee, including its receiver type for a method.
    pub fn for_callee(&self, name: &str) -> CallEffect {
        let mut effect = intrinsic_effects(name);
        if self.no_writes.contains(name) {
            effect.may_write_memory = false;
        }
        effect
    }
}

/// The existing numeric intrinsics have both properties. Other calls need declared effects.
pub(crate) fn intrinsic_effects(name: &str) -> CallEffect {
    let Some((ty, method)) = name.split_once('$').or_else(|| name.split_once("::")) else {
        return CallEffect::UNKNOWN;
    };
    let known = matches!(ty, "f16" | "bf16" | "f32" | "f64" | "i32" | "i64")
        && matches!(
            method,
            "exp"
                | "fast_exp"
                | "exp2"
                | "sqrt"
                | "abs"
                | "ln"
                | "log2"
                | "log10"
                | "sin"
                | "cos"
                | "tan"
                | "tanh"
                | "fast_tanh"
                | "floor"
                | "ceil"
                | "round"
                | "trunc"
                | "fract"
                | "copysign"
                | "mul_add"
                | "min"
                | "max"
                | "pow"
                | "powi"
                | "recip"
                | "to_bits"
                | "from_bits"
        );
    CallEffect {
        may_write_memory: !known,
        uniform_for_uniform_args: known,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_no_write_contract_does_not_promise_a_uniform_result() {
        let source = "fn value(x: i32) -> i32 ensures writes_only() { return x; }";
        let mut lexer = crate::lexer::Lexer::new(source);
        let tokens = lexer.tokenize();
        let program = crate::parser::Parser::new(&tokens, source).parse().unwrap();
        let effects = CallEffects::from_functions(program.functions.iter().map(|f| (&f.name, f)));
        assert_eq!(
            effects.for_callee("value"),
            CallEffect {
                may_write_memory: false,
                uniform_for_uniform_args: false,
            }
        );
    }

    #[test]
    fn an_unknown_callee_has_conservative_effects() {
        let effects = CallEffects::from_functions(std::iter::empty());
        assert_eq!(
            effects.for_callee("uncontracted"),
            CallEffect {
                may_write_memory: true,
                uniform_for_uniform_args: false,
            }
        );
    }

    #[test]
    fn an_unknown_method_has_conservative_effects() {
        let effects = CallEffects::from_functions(std::iter::empty());
        assert_eq!(
            effects.for_callee("Counter$is_finite"),
            CallEffect {
                may_write_memory: true,
                uniform_for_uniform_args: false,
            }
        );
    }

    #[test]
    fn numeric_intrinsics_keep_their_known_effects() {
        assert_eq!(
            intrinsic_effects("f32$abs"),
            CallEffect {
                may_write_memory: false,
                uniform_for_uniform_args: true,
            }
        );
    }
}
