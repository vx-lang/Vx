--===- reverse_a_list_in_place.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-allocations: 100000
-- `List.reverse` builds a cell of the same type for each cell that it takes apart, so it
-- reuses each one. The program allocates only the cells of `build`.

@[noinline] partial def build (n : UInt64) (acc : List UInt64) : List UInt64 :=
  if n == 0 then acc else build (n - 1) (n :: acc)

@[noinline] def sum : List UInt64 → UInt64 → UInt64
  | [], acc => acc
  | x :: xs, acc => sum xs (acc + x)

@[noinline] def rev (xs : List UInt64) : List UInt64 := xs.reverse

@[noinline] def firsts : List UInt64 → UInt64
  | [] => 0
  | x :: _ => x

def main : IO Unit := do
  let ys := rev (build 100000 [])
  IO.println (firsts ys)
  IO.println (sum ys 0)
