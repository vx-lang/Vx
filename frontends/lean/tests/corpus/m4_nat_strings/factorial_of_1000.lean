--===- factorial_of_1000.lean - Vx Lean frontend ---------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `1000!` has 2568 digits. `fact 20` is the largest factorial that fits in a `UInt64`, and
-- `fact 21` is the first one that does not.

@[noinline] def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

def main : IO Unit := do
  IO.println (fact 0)
  IO.println (fact 20)
  IO.println (fact 21)
  IO.println (fact 1000)
