--===- nat_subtraction_and_division_by_zero.lean - Vx Lean frontend *- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean's rules for `Nat`: a subtraction stops at zero, a division by zero gives 0, and a
-- remainder by zero gives the dividend. Each rule is checked on a small and a large value.

@[noinline] def sub (a b : Nat) : Nat := a - b

@[noinline] def div (a b : Nat) : Nat := a / b

@[noinline] def mod (a b : Nat) : Nat := a % b

@[noinline] def pred (a : Nat) : Nat := a.pred

def main : IO Unit := do
  IO.println (sub 3 5)
  IO.println (sub 5 3)
  IO.println (sub (2 ^ 100) (2 ^ 101))
  IO.println (sub (2 ^ 100) 1)
  IO.println (sub (2 ^ 64) (2 ^ 64 - 1))
  IO.println (div 7 0)
  IO.println (div (2 ^ 100) 0)
  IO.println (div (2 ^ 100) (2 ^ 36))
  IO.println (mod 7 0)
  IO.println (mod (2 ^ 100) 0)
  IO.println (mod (2 ^ 100 + 5) (2 ^ 64))
  IO.println (pred 0)
  IO.println (pred (2 ^ 64))
