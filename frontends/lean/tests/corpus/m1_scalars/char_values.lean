--===- char_values.lean - Vx Lean frontend ---------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A Char is a UInt32 in Lean's compiled code. The test compares characters and reads their code.

@[noinline] def isA (c : Char) : Bool := c == 'a'
@[noinline] def code (c : Char) : UInt32 := c.val
@[noinline] def before (a b : Char) : Bool := a < b

def main : IO Unit := do
  IO.println (isA 'a')
  IO.println (isA 'b')
  IO.println (code 'λ')
  IO.println (code '😀')
  IO.println (before 'a' 'b')
  IO.println (before 'z' 'A')
