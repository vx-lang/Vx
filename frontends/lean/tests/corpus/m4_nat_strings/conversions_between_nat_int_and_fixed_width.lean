--===- conversions_between_nat_int_and_fixed_width.lean - Vx Lean frontend *- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Conversions between `Nat`, `Int` and the fixed-width types. A conversion to a fixed-width
-- type keeps the low bits of the value. `Int.toNat` gives 0 for a negative value.

@[noinline] def natToUInt8 (n : Nat) : UInt8 := n.toUInt8

@[noinline] def natToUInt64 (n : Nat) : UInt64 := n.toUInt64

@[noinline] def natToInt64 (n : Nat) : Int64 := n.toInt64

@[noinline] def uint64ToNat (n : UInt64) : Nat := n.toNat

@[noinline] def uint8ToNat (n : UInt8) : Nat := n.toNat

@[noinline] def intToInt64 (n : Int) : Int64 := n.toInt64

@[noinline] def intToInt8 (n : Int) : Int8 := n.toInt8

@[noinline] def int8ToInt (n : Int8) : Int := n.toInt

@[noinline] def int64ToInt (n : Int64) : Int := n.toInt

@[noinline] def intToNat (n : Int) : Nat := n.toNat

@[noinline] def natAbs (n : Int) : Nat := n.natAbs

@[noinline] def natToInt (n : Nat) : Int := n

def main : IO Unit := do
  IO.println (natToUInt8 300)
  IO.println (natToUInt8 (2 ^ 100 + 7))
  IO.println (natToUInt64 (2 ^ 64 + 9))
  IO.println (natToInt64 (2 ^ 63))
  IO.println (natToInt64 (2 ^ 64 - 1))
  IO.println (uint64ToNat 18446744073709551615)
  IO.println (uint8ToNat 255)
  IO.println (intToInt64 (-(2 ^ 63)))
  IO.println (intToInt64 (2 ^ 64 + 3))
  IO.println (intToInt64 (-(2 ^ 64) - 3))
  IO.println (intToInt8 (-129))
  IO.println (int8ToInt (-128))
  IO.println (int64ToInt (-9223372036854775808))
  IO.println (intToNat (-5))
  IO.println (intToNat (2 ^ 70))
  IO.println (natAbs (-(2 ^ 70)))
  IO.println (natAbs (-(2 ^ 63)))
  IO.println (natToInt (2 ^ 64))
