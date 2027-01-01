--===- join_points_that_lead_to_a_tail_call.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- After an `if`, both branches continue with the same code, and that code makes a tail call.
-- Lean writes the shared code once, as a join point that both branches jump to. vxlc turns the
-- join point into a state of the loop, so that the tail call can continue the loop. walk runs
-- 10^7 steps, which overflows the stack at -O0 when the tail call stays a call.
-- vxlc-opt: 0,2

-- The number of steps of the Collatz sequence from n down to 1.
@[noinline] partial def collatz (n : UInt64) (steps : UInt32) : UInt32 :=
  if n == 1 then steps
  else
    let next := if n % 2 == 0 then n / 2 else 3 * n + 1
    collatz next (steps + 1)

-- Two join points one after the other. The second one makes the tail call, and the first one
-- jumps to it from both of its branches.
@[noinline] partial def walk (n : UInt32) (x : UInt32) : UInt32 :=
  if n == 0 then x
  else
    let a := if x % 3 == 0 then x / 3 else x + n
    let b := if a > 1000 then a - 1000 else a * 2
    walk (n - 1) b

def main : IO Unit := do
  IO.println (collatz 1 0)
  IO.println (collatz 6 0)
  IO.println (collatz 27 0)
  IO.println (collatz 837799 0)
  IO.println (walk 0 5)
  IO.println (walk 10 5)
  IO.println (walk 1000 7)
  IO.println (walk 10000000 7)
