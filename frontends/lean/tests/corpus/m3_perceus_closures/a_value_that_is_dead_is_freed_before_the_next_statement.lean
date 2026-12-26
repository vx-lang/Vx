--===- a_value_that_is_dead_is_freed_before_the_next_statement.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- vxlc-allocations: 1000
-- `tagged xs` holds `xs`, and `main` reads only its tag. vxlc drops the `Tagged` value right
-- after that read, so `List.map` gets the only reference to `xs` and reuses its cells. If the
-- value lived to the end of `main`, `List.map` would copy the list: 1000 more cells.

structure Tagged where
  list : List UInt64
  tag : UInt64

@[noinline] partial def build (n : UInt64) (acc : List UInt64) : List UInt64 :=
  if n == 0 then acc else build (n - 1) (n :: acc)

@[noinline] def sum : List UInt64 → UInt64 → UInt64
  | [], acc => acc
  | x :: xs, acc => sum xs (acc + x)

@[noinline] def tagged (xs : List UInt64) : Tagged := ⟨xs, 7⟩

@[noinline] def tagOf (t : Tagged) : UInt64 := t.tag

@[noinline] def addOne (xs : List UInt64) : List UInt64 := xs.map (fun x => x + 1)

def main : IO Unit := do
  let xs := build 1000 []
  let t := tagOf (tagged xs)
  let ys := addOne xs
  IO.println t
  IO.println (sum ys 0)
