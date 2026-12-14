--===- integer_to_float.lean - Vx Lean frontend ----------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- An integer converts to the nearest Float. The largest UInt64 rounds up to 2^64.

@[noinline] def ofU64 (a : UInt64) : UInt64 := a.toFloat.toBits
@[noinline] def ofU8 (a : UInt8) : UInt64 := a.toFloat.toBits
@[noinline] def ofI64 (a : Int64) : UInt64 := a.toFloat.toBits
@[noinline] def ofU32 (a : UInt32) : UInt32 := a.toFloat32.toBits

def main : IO Unit := do
  IO.println (ofU64 18446744073709551615)
  IO.println (ofU64 9007199254740993)
  IO.println (ofU8 255)
  IO.println (ofI64 (-1))
  IO.println (ofI64 (-9223372036854775808))
  IO.println (ofU32 16777217)
