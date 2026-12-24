--===- shift_by_the_width_or_more.lean - Vx Lean frontend ------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A shift of an unsigned value takes the amount modulo the width: `1 <<< 9 == 2` on UInt8.
-- In Vx, a shift by the width or more gives an undefined value.

@[noinline] def shl8 (a b : UInt8) : UInt8 := a <<< b
@[noinline] def shr8 (a b : UInt8) : UInt8 := a >>> b
@[noinline] def shl16 (a b : UInt16) : UInt16 := a <<< b
@[noinline] def shr16 (a b : UInt16) : UInt16 := a >>> b
@[noinline] def shl32 (a b : UInt32) : UInt32 := a <<< b
@[noinline] def shr32 (a b : UInt32) : UInt32 := a >>> b
@[noinline] def shl64 (a b : UInt64) : UInt64 := a <<< b
@[noinline] def shr64 (a b : UInt64) : UInt64 := a >>> b

def main : IO Unit := do
  IO.println (shl8 1 7)
  IO.println (shl8 1 8)
  IO.println (shl8 1 9)
  IO.println (shr8 128 8)
  IO.println (shr8 128 255)
  IO.println (shl16 1 16)
  IO.println (shl16 3 17)
  IO.println (shr16 32768 31)
  IO.println (shl32 1 32)
  IO.println (shl32 1 33)
  IO.println (shr32 2147483648 63)
  IO.println (shl64 1 64)
  IO.println (shl64 1 65)
  IO.println (shr64 9223372036854775808 127)
