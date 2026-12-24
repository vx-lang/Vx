--===- recursion.lean - Vx Lean frontend -----------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Functions that call themselves or each other. In sumTo and fib, the call is not the last
-- thing the function does, so each call keeps a frame on the stack. isEven and isOdd call each
-- other as the last thing they do: m1_loops tests that form.

@[noinline] partial def sumTo (n : UInt32) : UInt32 := if n == 0 then 0 else n + sumTo (n - 1)

@[noinline] partial def fib (n : UInt64) : UInt64 := if n < 2 then n else fib (n - 1) + fib (n - 2)

mutual
@[noinline] partial def isEven (n : UInt16) : Bool := if n == 0 then true else isOdd (n - 1)
@[noinline] partial def isOdd (n : UInt16) : Bool := if n == 0 then false else isEven (n - 1)
end

def main : IO Unit := do
  IO.println (sumTo 100)
  IO.println (sumTo 100000)
  IO.println (fib 30)
  IO.println (isEven 1000)
  IO.println (isOdd 1000)
