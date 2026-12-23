--===- nat_bitwise_operations_and_shifts.lean - Vx Lean frontend *- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `&&&`, `|||`, `^^^`, `<<<` and `>>>` on `Nat`, and `Nat.gcd` and `Nat.log2`. The values
-- are on each side of `2^64`, so that a result moves from a small value to a large one, and back.

@[noinline] def land (a b : Nat) : Nat := a &&& b

@[noinline] def lor (a b : Nat) : Nat := a ||| b

@[noinline] def lxor (a b : Nat) : Nat := a ^^^ b

@[noinline] def shl (a b : Nat) : Nat := a <<< b

@[noinline] def shr (a b : Nat) : Nat := a >>> b

@[noinline] def gcd (a b : Nat) : Nat := Nat.gcd a b

@[noinline] def log2 (a : Nat) : Nat := Nat.log2 a

def main : IO Unit := do
  IO.println (land (2 ^ 100 + 12) 10)
  IO.println (land (2 ^ 100 + 2 ^ 70) (2 ^ 70 + 1))
  IO.println (lor (2 ^ 64) 1)
  IO.println (lor 12 10)
  IO.println (lxor (2 ^ 64 + 5) (2 ^ 64))
  IO.println (lxor 12 10)
  IO.println (shl 1 63)
  IO.println (shl 1 64)
  IO.println (shl 3 200)
  IO.println (shl 0 1000)
  IO.println (shr (2 ^ 64) 1)
  IO.println (shr (2 ^ 200) 199)
  IO.println (shr 5 100)
  IO.println (gcd (2 ^ 100) (6 ^ 40))
  IO.println (gcd 0 7)
  IO.println (gcd 12 18)
  IO.println (log2 0)
  IO.println (log2 1)
  IO.println (log2 (2 ^ 64 - 1))
  IO.println (log2 (2 ^ 64))
  IO.println (log2 (10 ^ 100))
