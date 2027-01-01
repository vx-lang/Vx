--===- list_functions_from_lean.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Functions on Lean's own `List`, from `Init`, at two element types. Lean compiles some of them
-- to a `_redArg` copy without the type parameters, such as `List.reverse` and `List.length`.

@[noinline] def digits : List UInt64 → UInt64 → UInt64
  | [], acc => acc
  | x :: xs, acc => digits xs (acc * 10 + x)

@[noinline] def count : List Nat → Nat
  | [] => 0
  | x :: xs => x + count xs

@[noinline] def nats (n : Nat) : List Nat := List.replicate n 1000000000000000000000

def main : IO Unit := do
  IO.println (digits (List.reverse [1, 2, 3, 4]) 0)
  IO.println (digits ([1, 2] ++ [3, 4]) 0)
  IO.println (count (nats 3))
  IO.println (count (List.reverse (nats 2 ++ [7])))
  IO.println ((nats 4).length)
