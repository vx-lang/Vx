--===- natural_numbers_as_an_inductive_type.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Natural numbers as `zero` and `succ`. `add` and `mul` work on this form, and `toU64` counts the
-- `succ`s. This type is not Lean's `Nat`, so it is an enum with one recursive constructor.

inductive N where
  | zero
  | succ (n : N)

@[noinline] def add : N → N → N
  | n, .zero => n
  | n, .succ m => .succ (add n m)

@[noinline] def mul : N → N → N
  | _, .zero => .zero
  | n, .succ m => add (mul n m) n

@[noinline] def ofU64 : Nat → N
  | 0 => .zero
  | k + 1 => .succ (ofU64 k)

@[noinline] def toU64 : N → UInt64
  | .zero => 0
  | .succ n => toU64 n + 1

def main : IO Unit := do
  IO.println (toU64 (add (ofU64 3) (ofU64 4)))
  IO.println (toU64 (mul (ofU64 6) (ofU64 7)))
