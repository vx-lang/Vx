--===- generic_functions_that_call_generic_functions.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `twiceSwap` calls `swap` twice, and `swap` calls `mkPair`. Each has type parameters, so a copy
-- of `twiceSwap` asks for copies of `swap` and `mkPair` at the same and at swapped types.

@[noinline] def mkPair {α β : Type} (a : α) (b : β) : α × β := (a, b)

@[noinline] def swap {α β : Type} (p : α × β) : β × α := mkPair p.2 p.1

@[noinline] def twiceSwap {α β : Type} (p : α × β) : α × β := swap (swap p)

@[noinline] def score (p : UInt64 × Bool) : UInt64 := if p.2 then p.1 else 0

@[noinline] def score2 (p : Nat × UInt64) : Nat := p.1 + p.2.toNat

def main : IO Unit := do
  IO.println (score (twiceSwap (5, true)))
  IO.println (score (swap (false, 6)))
  IO.println (score2 (twiceSwap (100000000000000000000, 1)))
