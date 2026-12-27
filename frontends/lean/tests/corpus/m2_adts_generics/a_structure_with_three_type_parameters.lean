--===- a_structure_with_three_type_parameters.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Triple α β γ` at two lists of types. `rotate` moves each field one place, so the type of the
-- result differs from the type of the argument.

structure Triple (α β γ : Type) where
  a : α
  b : β
  c : γ

@[noinline] def rotate {α β γ : Type} (t : Triple α β γ) : Triple β γ α := { a := t.b, b := t.c, c := t.a }

@[noinline] def score (t : Triple Bool UInt64 Nat) : Nat :=
  (if t.a then 1 else 0) + t.b.toNat + t.c

def main : IO Unit := do
  let t : Triple UInt64 Nat Bool := { a := 5, b := 100000000000000000000, c := true }
  IO.println (score (rotate (rotate t)))
  let u : Triple Nat Bool UInt64 := { a := 3, b := false, c := 9 }
  IO.println (score (rotate u))
