--===- remainder_by_zero_gives_the_dividend.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- In Lean, `x % 0 == x` on every unsigned type. Vx stops the program on a remainder by zero.

@[noinline] def mod8 (a b : UInt8) : UInt8 := a % b
@[noinline] def mod16 (a b : UInt16) : UInt16 := a % b
@[noinline] def mod32 (a b : UInt32) : UInt32 := a % b
@[noinline] def mod64 (a b : UInt64) : UInt64 := a % b
@[noinline] def modSize (a b : USize) : USize := a % b

def main : IO Unit := do
  IO.println (mod8 200 0)
  IO.println (mod8 200 7)
  IO.println (mod16 65535 0)
  IO.println (mod16 65535 256)
  IO.println (mod32 7 0)
  IO.println (mod32 4294967295 10)
  IO.println (mod64 18446744073709551615 0)
  IO.println (mod64 18446744073709551615 7)
  IO.println (modSize 99 0)
  IO.println (modSize 99 4)
