--===- float_to_unsigned_saturates.lean - Vx Lean frontend -----*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A Float converts to an unsigned integer by rounding toward zero. A value below zero or a NaN
-- gives 0, and a value too large gives the largest value. A Vx `as` gives an undefined value
-- there.

@[noinline] def to8 (a : Float) : UInt8 := a.toUInt8
@[noinline] def to16 (a : Float) : UInt16 := a.toUInt16
@[noinline] def to32 (a : Float) : UInt32 := a.toUInt32
@[noinline] def to64 (a : Float) : UInt64 := a.toUInt64
@[noinline] def toSize (a : Float) : USize := a.toUSize
@[noinline] def nan (a : Float) : Float := a / a

def main : IO Unit := do
  IO.println (to8 255.9)
  IO.println (to8 256.0)
  IO.println (to8 (-0.5))
  IO.println (to8 (nan 0.0))
  IO.println (to16 70000.0)
  IO.println (to32 (-1e9))
  IO.println (to32 4294967295.5)
  IO.println (to64 1e19)
  IO.println (to64 18446744073709551616.0)
  IO.println (to64 (1.0 / 0.0))
  IO.println (toSize 12345.678)
