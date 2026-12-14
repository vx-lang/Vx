--===- division_by_zero_gives_zero.lean - Vx Lean frontend -----*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- In Lean, `x / 0 == 0` on every unsigned type. Vx stops the program on a division by zero, so
-- the generated code must not use Vx `/` for it.

@[noinline] def div8 (a b : UInt8) : UInt8 := a / b
@[noinline] def div16 (a b : UInt16) : UInt16 := a / b
@[noinline] def div32 (a b : UInt32) : UInt32 := a / b
@[noinline] def div64 (a b : UInt64) : UInt64 := a / b
@[noinline] def divSize (a b : USize) : USize := a / b

def main : IO Unit := do
  IO.println (div8 200 0)
  IO.println (div8 200 7)
  IO.println (div16 65535 0)
  IO.println (div16 65535 256)
  IO.println (div32 7 0)
  IO.println (div32 4294967295 3)
  IO.println (div64 18446744073709551615 0)
  IO.println (div64 18446744073709551615 10)
  IO.println (divSize 99 0)
  IO.println (divSize 99 4)
