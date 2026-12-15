--===- signed_division_and_remainder.lean - Vx Lean frontend ---*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Division of Int8 to Int64 rounds toward zero. Lean gives `x / 0 == 0`, `x % 0 == x`,
-- `MIN / -1 == MIN` and `MIN % -1 == 0`. Vx stops the program on all four.

@[noinline] def div8 (a b : Int8) : Int8 := a / b
@[noinline] def mod8 (a b : Int8) : Int8 := a % b
@[noinline] def div16 (a b : Int16) : Int16 := a / b
@[noinline] def div32 (a b : Int32) : Int32 := a / b
@[noinline] def mod32 (a b : Int32) : Int32 := a % b
@[noinline] def div64 (a b : Int64) : Int64 := a / b
@[noinline] def mod64 (a b : Int64) : Int64 := a % b

def main : IO Unit := do
  IO.println (div8 (-7) 2)
  IO.println (mod8 (-7) 2)
  IO.println (div8 (-128) (-1))
  IO.println (mod8 (-128) (-1))
  IO.println (div8 5 0)
  IO.println (mod8 (-5) 0)
  IO.println (div16 (-32768) (-1))
  IO.println (div32 (-2147483648) (-1))
  IO.println (mod32 (-2147483648) (-1))
  IO.println (div64 (-9223372036854775808) (-1))
  IO.println (mod64 7 (-3))
