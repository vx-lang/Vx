--===- bitwise_operations.lean - Vx Lean frontend --------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `&&&`, `|||` and `^^^` on each unsigned type.

@[noinline] def bits8 (a b : UInt8) : UInt8 := (a &&& b) ||| (a ^^^ b)
@[noinline] def and16 (a b : UInt16) : UInt16 := a &&& b
@[noinline] def or32 (a b : UInt32) : UInt32 := a ||| b
@[noinline] def xor64 (a b : UInt64) : UInt64 := a ^^^ b

def main : IO Unit := do
  IO.println (bits8 0xF0 0x3C)
  IO.println (and16 0xFF00 0x0FF0)
  IO.println (or32 0x80000000 1)
  IO.println (xor64 0xFFFFFFFFFFFFFFFF 0x0123456789ABCDEF)
