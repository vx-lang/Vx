--===- unsigned_arithmetic_wraps.lean - Vx Lean frontend -------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `+`, `-` and `*` on UInt8 to UInt64 wrap around at the width of the type.

@[noinline] def add8 (a b : UInt8) : UInt8 := a + b
@[noinline] def sub8 (a b : UInt8) : UInt8 := a - b
@[noinline] def mul8 (a b : UInt8) : UInt8 := a * b
@[noinline] def add16 (a b : UInt16) : UInt16 := a + b
@[noinline] def sub16 (a b : UInt16) : UInt16 := a - b
@[noinline] def mul16 (a b : UInt16) : UInt16 := a * b
@[noinline] def add32 (a b : UInt32) : UInt32 := a + b
@[noinline] def sub32 (a b : UInt32) : UInt32 := a - b
@[noinline] def mul32 (a b : UInt32) : UInt32 := a * b
@[noinline] def add64 (a b : UInt64) : UInt64 := a + b
@[noinline] def sub64 (a b : UInt64) : UInt64 := a - b
@[noinline] def mul64 (a b : UInt64) : UInt64 := a * b

def main : IO Unit := do
  IO.println (add8 250 10)
  IO.println (sub8 3 5)
  IO.println (mul8 16 17)
  IO.println (add16 65535 2)
  IO.println (sub16 0 1)
  IO.println (mul16 300 300)
  IO.println (add32 4294967295 4294967295)
  IO.println (sub32 1 2)
  IO.println (mul32 65536 65537)
  IO.println (add64 18446744073709551615 3)
  IO.println (sub64 0 18446744073709551615)
  IO.println (mul64 4294967296 4294967297)
