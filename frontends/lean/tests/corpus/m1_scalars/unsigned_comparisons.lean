--===- unsigned_comparisons.lean - Vx Lean frontend ------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `==`, `<` and `<=` on unsigned values compare them without a sign: 255 > 1 on UInt8.

@[noinline] def lt8 (a b : UInt8) : Bool := a < b
@[noinline] def le16 (a b : UInt16) : Bool := a ≤ b
@[noinline] def eq32 (a b : UInt32) : Bool := a == b
@[noinline] def gt64 (a b : UInt64) : Bool := a > b
@[noinline] def ge64 (a b : UInt64) : Bool := a ≥ b

def main : IO Unit := do
  IO.println (lt8 1 255)
  IO.println (lt8 255 1)
  IO.println (le16 7 7)
  IO.println (le16 8 7)
  IO.println (eq32 4294967295 4294967295)
  IO.println (eq32 0 1)
  IO.println (gt64 18446744073709551615 1)
  IO.println (ge64 3 4)
