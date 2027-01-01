--===- simplify_an_arithmetic_expression.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- An arithmetic expression with constants, a variable, `+` and `*`. `simp` removes `0 + e`,
-- `1 * e` and `0 * e`, and `eval` computes the value. Both must agree before and after `simp`.

inductive Expr where
  | num (n : UInt64)
  | var
  | add (a b : Expr)
  | mul (a b : Expr)

@[noinline] def simp : Expr → Expr
  | .add a b =>
    match simp a, simp b with
    | .num 0, e => e
    | e, .num 0 => e
    | a, b => .add a b
  | .mul a b =>
    match simp a, simp b with
    | .num 0, _ => .num 0
    | _, .num 0 => .num 0
    | .num 1, e => e
    | e, .num 1 => e
    | a, b => .mul a b
  | e => e

@[noinline] def eval (x : UInt64) : Expr → UInt64
  | .num n => n
  | .var => x
  | .add a b => eval x a + eval x b
  | .mul a b => eval x a * eval x b

@[noinline] def size : Expr → Nat
  | .add a b | .mul a b => size a + size b + 1
  | _ => 1

def main : IO Unit := do
  let e := Expr.add (.mul (.num 1) .var) (.mul (.num 0) (.add .var (.num 3)))
  IO.println (eval 7 e)
  IO.println (eval 7 (simp e))
  IO.println (size e)
  IO.println (size (simp e))
