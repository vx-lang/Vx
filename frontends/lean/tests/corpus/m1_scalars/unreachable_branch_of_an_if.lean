--===- unreachable_branch_of_an_if.lean - Vx Lean frontend -----*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Each function returns a UInt8 and has a branch that a proof rules out. Lean marks that branch
-- unreachable, and vxlc puts it in the `else` of an `if`. vxc must accept that `if`.

@[noinline] def onlyTrue (b : Bool) (h : b = true) : UInt8 :=
  match b, h with
  | true, _ => 7

@[noinline] def addOne (x : UInt8) (h : x < 10) : UInt8 :=
  if h2 : x < 10 then x + 1 else absurd h h2

def main : IO Unit := do
  IO.println (onlyTrue true rfl)
  IO.println (addOne 3 (by decide))
