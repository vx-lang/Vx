--===- enum_without_fields.lean - Vx Lean frontend -------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- An inductive type whose constructors have no fields becomes a Vx enum. The test matches on it
-- and returns one from a function.

inductive Color where
  | red | green | blue

@[noinline] def code (c : Color) : UInt8 := match c with
  | .red => 1 | .green => 2 | .blue => 3

@[noinline] def next (c : Color) : Color := match c with
  | .red => .green | .green => .blue | .blue => .red

@[noinline] def same (a b : Color) : Bool := code a == code b

def main : IO Unit := do
  IO.println (code .red)
  IO.println (code (next .green))
  IO.println (code (next (next (next .blue))))
  IO.println (same .red (next .blue))
  IO.println (same .red .green)
