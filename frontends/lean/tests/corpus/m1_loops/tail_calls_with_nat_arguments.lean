--===- tail_calls_with_nat_arguments.lean - Vx Lean frontend ---*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Tail calls that pass a `Nat`. vxlc clones a `Nat` that the code passes as a value, so each
-- new value of a parameter is a clone, a literal or a new variable.
-- vxlc-opt: 0,2

-- Calls itself 10^7 times. Without the Vx loop, the program at -O0 overflows the stack.
def sumTo : Nat → Nat → Nat
  | 0, acc => acc
  | n + 1, acc => sumTo n (acc + n + 1)

-- Each parameter gets a clone of the old value of the other one.
@[noinline] partial def swap (a b : Nat) (k : UInt32) : Nat :=
  if k == 0 then a * 10 + b else swap b a (k - 1)

-- A tail call that gives a parameter a literal: a small one, and one above 2^64. After the
-- large literal, k is 0, so `restart` returns it.
@[noinline] partial def restart (n : Nat) (k : UInt32) : Nat :=
  if k == 0 then n
  else if k == 5 then restart 1000 (k - 1)
  else if k == 8 then restart 1180591620717411303424 0
  else restart (n + 1) (k - 1)

def main : IO Unit := do
  IO.println (sumTo 10000000 0)
  IO.println (swap 1 2 0)
  IO.println (swap 1 2 1)
  IO.println (swap 1 2 10000001)
  IO.println (restart 0 3)
  IO.println (restart 0 7)
  IO.println (restart 0 10)
