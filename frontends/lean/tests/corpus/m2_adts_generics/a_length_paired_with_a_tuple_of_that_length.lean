--===- a_length_paired_with_a_tuple_of_that_length.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Σ n, Tuple n` holds a length and a tuple of that length. The type of the second field depends
-- on the first, so the second field is a `DynVal`.

def Tuple : Nat → Type
  | 0 => Unit
  | n + 1 => UInt64 × Tuple n

@[noinline] def build : (n : Nat) → Tuple n
  | 0 => ()
  | n + 1 => (n.toUInt64 * 2, build n)

@[noinline] def total : (n : Nat) → Tuple n → UInt64
  | 0, _ => 0
  | n + 1, (a, t) => a + total n t

@[noinline] def pack (n : Nat) : (k : Nat) × Tuple k := ⟨n, build n⟩

@[noinline] def unpack (p : (k : Nat) × Tuple k) : UInt64 := total p.1 p.2

def main : IO Unit := do
  IO.println (unpack (pack 4))
  IO.println (unpack (pack 0))
