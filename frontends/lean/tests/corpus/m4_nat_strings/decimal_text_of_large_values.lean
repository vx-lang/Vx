--===- decimal_text_of_large_values.lean - Vx Lean frontend ----*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- The decimal text of values on each side of `2^63` and `2^64`, where a small value becomes a
-- large one, and of values with hundreds of digits. The powers are computed at run time.

@[noinline] def natPow (b e : Nat) : Nat := b ^ e

@[noinline] def intPow (b : Int) (e : Nat) : Int := b ^ e

@[noinline] def natPred (n : Nat) : Nat := n - 1

@[noinline] def intNeg (n : Int) : Int := -n

def main : IO Unit := do
  IO.println (natPred (natPow 2 64))
  IO.println (natPow 2 64)
  IO.println (natPow 2 200)
  IO.println (natPow 10 300)
  IO.println (natPred (natPow 10 300))
  IO.println (intPow (-2) 63)
  IO.println (intPow (-2) 64)
  IO.println (intPow (-3) 201)
  IO.println (intNeg (intPow 2 63))
  IO.println (intNeg (intPow 2 64))
  IO.println (intNeg 0)
  IO.println 123456789012345678901234567890
  IO.println (-98765432109876543210987654321 : Int)
