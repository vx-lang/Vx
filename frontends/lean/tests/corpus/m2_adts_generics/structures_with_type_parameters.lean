--===- structures_with_type_parameters.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Option` and `Prod` at several types, and a structure of the program with a type parameter.
-- A type with a `Nat` field is not `Copy`, so vxlc generates its `Clone`.

structure Pair (α : Type) where
  first : α
  second : α

@[noinline] def swap {α : Type} (p : Pair α) : Pair α := { first := p.second, second := p.first }

@[noinline] def firstNat (p : Pair Nat) : Nat := p.first

@[noinline] def firstU (p : Pair UInt64) : UInt64 := p.first

@[noinline] def getOr {α : Type} (o : Option α) (d : α) : α :=
  match o with
  | some x => x
  | none => d

@[noinline] def find (n : UInt64) : Option UInt64 := if n % 2 == 0 then some (n / 2) else none

@[noinline] def total (p : Nat × Bool) : Nat := if p.2 then p.1 * 2 else p.1

def main : IO Unit := do
  IO.println (firstNat (swap { first := 1, second := 100000000000000000000 }))
  IO.println (firstU (swap { first := 1, second := 2 }))
  IO.println (getOr (find 10) 99)
  IO.println (getOr (find 11) 99)
  IO.println (getOr (some 3) (4 : Nat))
  IO.println (total (100000000000000000000, true))
  IO.println (total (5, false))
