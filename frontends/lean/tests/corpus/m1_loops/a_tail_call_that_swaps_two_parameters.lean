--===- a_tail_call_that_swaps_two_parameters.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `swap b a (k - 1)` gives each parameter the old value of the other one. vxlc must compute
-- all the new values before it changes any parameter. If it assigned `a := b` first, then
-- `b := a` would read the new `a`, and both would hold the old `b`.

@[noinline] partial def swap (a b : UInt64) (k : UInt32) : UInt64 :=
  if k == 0 then a * 10 + b else swap b a (k - 1)

-- Three parameters that turn around in a circle.
@[noinline] partial def rotate (a b c : UInt8) (k : UInt32) : UInt32 :=
  if k == 0 then a.toUInt32 * 100 + b.toUInt32 * 10 + c.toUInt32 else rotate b c a (k - 1)

def main : IO Unit := do
  IO.println (swap 1 2 0)
  IO.println (swap 1 2 1)
  IO.println (swap 1 2 2)
  IO.println (swap 1 2 3)
  IO.println (rotate 1 2 3 1)
  IO.println (rotate 1 2 3 2)
  IO.println (rotate 1 2 3 3)
