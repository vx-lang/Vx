--===- nat_and_int_comparisons.lean - Vx Lean frontend ---------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `==`, `<` and `<=` on `Nat` and `Int`, with small and large values, and with negative values
-- of each size. `<` on two equal values gives `false`, and `<=` gives `true`.

@[noinline] def natEq (a b : Nat) : Bool := a == b

@[noinline] def natLt (a b : Nat) : Bool := a < b

@[noinline] def natLe (a b : Nat) : Bool := a ≤ b

@[noinline] def intEq (a b : Int) : Bool := a == b

@[noinline] def intLt (a b : Int) : Bool := a < b

@[noinline] def intLe (a b : Int) : Bool := a ≤ b

def main : IO Unit := do
  IO.println (natEq (2 ^ 64) (2 ^ 64))
  IO.println (natEq (2 ^ 64) (2 ^ 64 + 1))
  IO.println (natLt (2 ^ 64 - 1) (2 ^ 64))
  IO.println (natLt (2 ^ 64) 5)
  IO.println (natLt 7 7)
  IO.println (natLt (2 ^ 64) (2 ^ 64))
  IO.println (natLe (2 ^ 100) (2 ^ 100))
  IO.println (natLe 3 2)
  IO.println (intEq (-(2 ^ 64)) (-(2 ^ 64)))
  IO.println (intEq (-1) 1)
  IO.println (intLt (-(2 ^ 100)) (-5))
  IO.println (intLt (-5) (-(2 ^ 100)))
  IO.println (intLt (-(2 ^ 63)) (2 ^ 63))
  IO.println (intLt (-7) (-7))
  IO.println (intLt (-(2 ^ 64)) (-(2 ^ 64)))
  IO.println (intLe (2 ^ 63) (-(2 ^ 63)))
  IO.println (intLe 0 0)
