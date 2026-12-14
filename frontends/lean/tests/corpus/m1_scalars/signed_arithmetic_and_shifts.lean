--===- signed_arithmetic_and_shifts.lean - Vx Lean frontend ----*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Int8 to Int64 wrap on overflow. A right shift copies the sign bit, and a shift takes the amount
-- modulo the width.

@[noinline] def add8 (a b : Int8) : Int8 := a + b
@[noinline] def mul16 (a b : Int16) : Int16 := a * b
@[noinline] def neg32 (a : Int32) : Int32 := -a
@[noinline] def shr8 (a b : Int8) : Int8 := a >>> b
@[noinline] def shl64 (a b : Int64) : Int64 := a <<< b
@[noinline] def shr64 (a b : Int64) : Int64 := a >>> b

def main : IO Unit := do
  IO.println (add8 127 1)
  IO.println (mul16 300 300)
  IO.println (neg32 (-2147483648))
  IO.println (shr8 (-128) 3)
  IO.println (shr8 (-128) 9)
  IO.println (shl64 1 63)
  IO.println (shl64 1 64)
  IO.println (shr64 (-1) 70)
