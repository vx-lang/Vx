--===- one_closure_used_at_two_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `applyN` has a type parameter. The program calls it with a closure on `UInt64` and with a
-- closure on `Nat`, so vxlc makes two closure enums, one for each type.

@[noinline] def applyN {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | n + 1, x => applyN f n (f x)

def main : IO Unit := do
  IO.println (applyN (fun (x : UInt64) => x * 3) 5 1)
  IO.println (applyN (fun (x : Nat) => x * 3) 50 1)
