--===- a_tuple_whose_type_depends_on_its_length.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Tuple n` is `Unit` for 0 and a pair for any other `n`, so its type depends on a value. vxlc
-- cannot give it one type, so `build` returns a `DynVal` and `total` takes one.

def Tuple : Nat → Type
  | 0 => Unit
  | n + 1 => UInt64 × Tuple n

@[noinline] def build : (n : Nat) → Tuple n
  | 0 => ()
  | n + 1 => (n.toUInt64 + 1, build n)

@[noinline] def total : (n : Nat) → Tuple n → UInt64
  | 0, _ => 0
  | n + 1, (a, t) => a + total n t

def main : IO Unit := do
  IO.println (total 5 (build 5))
  IO.println (total 0 (build 0))
