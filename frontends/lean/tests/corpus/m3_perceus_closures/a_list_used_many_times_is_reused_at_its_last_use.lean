--===- a_list_used_many_times_is_reused_at_its_last_use.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-allocations: 1000
-- `main` uses `xs` four times. The first three uses get a new reference, and the last one gets
-- `xs` itself. By then the other references are gone, so `List.map` reuses every cell.

@[noinline] partial def build (n : UInt64) (acc : List UInt64) : List UInt64 :=
  if n == 0 then acc else build (n - 1) (n :: acc)

@[noinline] def sum : List UInt64 → UInt64 → UInt64
  | [], acc => acc
  | x :: xs, acc => sum xs (acc + x)

@[noinline] def len : List UInt64 → UInt64
  | [] => 0
  | _ :: xs => len xs + 1

@[noinline] def addOne (xs : List UInt64) : List UInt64 := xs.map (fun x => x + 1)

def main : IO Unit := do
  let xs := build 1000 []
  let a := sum xs 0
  let b := len xs
  let c := sum xs 5
  let ys := addOne xs
  IO.println a
  IO.println b
  IO.println c
  IO.println (sum ys 0)
