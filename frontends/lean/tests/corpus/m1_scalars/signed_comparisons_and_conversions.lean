--===- signed_comparisons_and_conversions.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Comparisons of Int8 to Int64 use the sign: -1 < 1. A conversion to a larger signed type
-- copies the sign bit.

@[noinline] def lt8 (a b : Int8) : Bool := a < b
@[noinline] def le64 (a b : Int64) : Bool := a ≤ b
@[noinline] def widen (a : Int8) : Int64 := a.toInt64
@[noinline] def narrow (a : Int32) : Int8 := a.toInt8

def main : IO Unit := do
  IO.println (lt8 (-1) 1)
  IO.println (lt8 1 (-1))
  IO.println (le64 (-9223372036854775808) 0)
  IO.println (widen (-5))
  IO.println (widen 127)
  IO.println (narrow 200)
  IO.println (narrow (-129))
