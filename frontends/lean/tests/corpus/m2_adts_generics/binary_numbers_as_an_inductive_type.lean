--===- binary_numbers_as_an_inductive_type.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A positive number in binary: `one`, `bit0 n` (2n) and `bit1 n` (2n + 1). `succ` adds one with a
-- carry, and `value` reads the number back.

inductive Bin where
  | one
  | bit0 (n : Bin)
  | bit1 (n : Bin)

@[noinline] def succ : Bin → Bin
  | .one => .bit0 .one
  | .bit0 n => .bit1 n
  | .bit1 n => .bit0 (succ n)

@[noinline] def value : Bin → UInt64
  | .one => 1
  | .bit0 n => 2 * value n
  | .bit1 n => 2 * value n + 1

@[noinline] def iterate : Nat → Bin → Bin
  | 0, b => b
  | k + 1, b => iterate k (succ b)

@[noinline] def bits : Bin → Nat
  | .one => 1
  | .bit0 n | .bit1 n => bits n + 1

def main : IO Unit := do
  IO.println (value (iterate 99 .one))
  IO.println (bits (iterate 99 .one))
  IO.println (value (iterate 1023 .one))
