--===- structure_fields.lean - Vx Lean frontend ----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A structure becomes a Vx struct. The test builds one, reads its fields, and passes the same
-- value to two functions.

structure Point where
  x : UInt32
  y : UInt32

@[noinline] def make (a : UInt32) : Point := { x := a, y := a + 1 }
@[noinline] def sum (p : Point) : UInt32 := p.x + p.y
@[noinline] def diff (p : Point) : UInt32 := p.y - p.x
@[noinline] def both (p : Point) : UInt32 := sum p * diff p
@[noinline] def swap (p : Point) : Point := { x := p.y, y := p.x }

def main : IO Unit := do
  IO.println (sum (make 4000000000))
  IO.println (both (make 7))
  IO.println (diff (swap (make 7)))
