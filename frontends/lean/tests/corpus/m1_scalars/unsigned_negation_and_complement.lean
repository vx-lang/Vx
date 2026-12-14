--===- unsigned_negation_and_complement.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `-x` on an unsigned type is `0 - x`, so it wraps. `~~~x` flips every bit.

@[noinline] def neg8 (a : UInt8) : UInt8 := -a
@[noinline] def neg64 (a : UInt64) : UInt64 := -a
@[noinline] def not8 (a : UInt8) : UInt8 := ~~~a
@[noinline] def not16 (a : UInt16) : UInt16 := ~~~a
@[noinline] def not32 (a : UInt32) : UInt32 := ~~~a
@[noinline] def not64 (a : UInt64) : UInt64 := ~~~a

def main : IO Unit := do
  IO.println (neg8 1)
  IO.println (neg8 0)
  IO.println (neg64 5)
  IO.println (not8 0)
  IO.println (not16 1)
  IO.println (not32 0xF0F0F0F0)
  IO.println (not64 0)
