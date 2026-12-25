--===- zip_two_lists_of_different_types.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `zip` pairs a list of `UInt64` with a list of `Bool`. The result has the type
-- `List (UInt64 × Bool)`, which is a third list type.

@[noinline] def zip {α β : Type} : List α → List β → List (α × β)
  | a :: as, b :: bs => (a, b) :: zip as bs
  | _, _ => []

@[noinline] def pick : List (UInt64 × Bool) → UInt64
  | [] => 0
  | (n, true) :: xs => n + pick xs
  | (_, false) :: xs => pick xs

def main : IO Unit := do
  IO.println (pick (zip [1, 2, 3, 4, 5] [true, false, true, true]))
  IO.println (pick (zip [10, 20] []))
