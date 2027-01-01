--===- a_function_that_calls_itself_in_tail_position.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Functions that call themselves as the last thing they do (a tail call). vxlc turns each one
-- into a loop that changes the parameters. sumTo runs 10^7 steps, which overflows the stack
-- without the loop at -O0.
-- vxlc-opt: 0,2

@[noinline] partial def sumTo (n acc : UInt64) : UInt64 :=
  if n == 0 then acc else sumTo (n - 1) (acc + n)

-- The parameter `step` keeps its value in each call.
@[noinline] partial def countSteps (n : UInt32) (step : UInt32) (count : UInt32) : UInt32 :=
  if n < step then count else countSteps (n - step) step (count + 1)

-- Each `if` branch makes its own tail call.
@[noinline] partial def digitSum (n : UInt64) (acc : UInt64) : UInt64 :=
  if n == 0 then acc
  else if n % 10 == 0 then digitSum (n / 10) acc
  else digitSum (n / 10) (acc + n % 10)

def main : IO Unit := do
  IO.println (sumTo 10 0)
  IO.println (sumTo 10000000 0)
  IO.println (countSteps 100 7 0)
  IO.println (countSteps 3 7 0)
  IO.println (digitSum 9081726354 0)
  IO.println (digitSum 0 5)
