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
-- In ping, both branches of an `if` continue with the same code (a join point), and that code
-- calls pong. So the join point becomes a state of the merged loop too.
-- vxlc-opt: 0,2

mutual
@[noinline] partial def isEven (n : UInt32) : Bool := if n == 0 then true else isOdd (n - 1)
@[noinline] partial def isOdd (n : UInt32) : Bool := if n == 0 then false else isEven (n - 1)
end

mutual
@[noinline] partial def ping (n : UInt32) (acc : UInt64) : UInt64 :=
  if n == 0 then acc
  else
    let next := if n % 3 == 0 then acc * 3 else acc + n.toUInt64
    pong (n - 1) next
@[noinline] partial def pong (n : UInt32) (acc : UInt64) : UInt64 :=
  if n == 0 then acc + 1 else ping (n - 1) (acc ^^^ n.toUInt64)
end

def main : IO Unit := do
  IO.println (isEven 10000000)
  IO.println (isEven 9999999)
  IO.println (isOdd 10000000)
  IO.println (isOdd 0)
  IO.println (isOdd 9999999)
  IO.println (ping 10000000 1)
  IO.println (ping 7 0)
  IO.println (pong 7 0)
