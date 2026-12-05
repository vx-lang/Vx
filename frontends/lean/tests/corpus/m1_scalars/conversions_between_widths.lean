--===- conversions_between_widths.lean - Vx Lean frontend ------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A conversion to a smaller unsigned type keeps the low bits. A conversion to a larger one adds
-- zero bits.

@[noinline] def to8 (a : UInt32) : UInt8 := a.toUInt8
@[noinline] def to16 (a : UInt64) : UInt16 := a.toUInt16
@[noinline] def to32 (a : UInt64) : UInt32 := a.toUInt32
@[noinline] def to64 (a : UInt8) : UInt64 := a.toUInt64
@[noinline] def sizeTo32 (a : USize) : UInt32 := a.toUInt32
@[noinline] def toSize (a : UInt16) : USize := a.toUSize

def main : IO Unit := do
  IO.println (to8 0x12345678)
  IO.println (to16 0xFFFFFFFF0000ABCD)
  IO.println (to32 0x1FFFFFFFF)
  IO.println (to64 255)
  IO.println (sizeTo32 0xFFFFFFFFFFFFFFFF)
  IO.println (toSize 65535)
