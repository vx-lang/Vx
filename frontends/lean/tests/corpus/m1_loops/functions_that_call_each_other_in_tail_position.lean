--===- functions_that_call_each_other_in_tail_position.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- isEven and isOdd call each other 10^7 times. Each call is the last thing the function does
-- (a tail call). Vx does not guarantee that a tail call reuses the stack frame. So vxlc merges
-- the two functions into one loop. Without the loop, the program at -O0 overflows the stack.
-- vxlc-opt: 0,2

mutual
@[noinline] partial def isEven (n : UInt32) : Bool := if n == 0 then true else isOdd (n - 1)
@[noinline] partial def isOdd (n : UInt32) : Bool := if n == 0 then false else isEven (n - 1)
end

def main : IO Unit := do
  IO.println (isEven 10000000)
  IO.println (isEven 9999999)
  IO.println (isOdd 10000000)
  IO.println (isOdd 0)
