--===- tail_calls_with_int_arguments.lean - Vx Lean frontend ---*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Tail calls that pass an `Int`, as `tail_calls_with_nat_arguments.lean` does for a `Nat`. An
-- `Int` is not `Copy` either. The values go below zero and below -2^64.
-- vxlc-opt: 0,2

-- A function that calls only itself. Each parameter gets a clone of the old value of the other.
@[noinline] partial def swapInt (a b : Int) (k : UInt32) : Int :=
  if k == 0 then a * 10 + b else swapInt b a (k - 1)

-- Both branches of the `if` continue with the same code (a join point), and that code makes
-- the tail call. So the join point is a state of the loop, and it holds `x`.
@[noinline] partial def countDown (x : Int) (k : UInt32) : Int :=
  if k == 0 then x
  else
    let y := if k % 3 == 0 then x - 2 else x + 1
    countDown y (k - 1)

-- Two functions that call each other in tail position become one loop. Each one has a state
-- that holds the `Int`.
mutual
@[noinline] partial def intDown (x : Int) (k : UInt32) : Int :=
  if k == 0 then x else intUp (x - 3) (k - 1)
@[noinline] partial def intUp (x : Int) (k : UInt32) : Int :=
  if k == 0 then x else intDown (x + 1) (k - 1)
end

def main : IO Unit := do
  IO.println (swapInt (-1) 2 0)
  IO.println (swapInt (-1) 2 10000001)
  IO.println (countDown 0 0)
  IO.println (countDown 0 10)
  IO.println (countDown (-18446744073709551616) 10000000)
  IO.println (intDown 0 7)
  IO.println (intUp 5 10000000)
