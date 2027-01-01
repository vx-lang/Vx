--===- two_list_types_in_one_structure.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- `Both` holds a list of `UInt64` and a list of `Bool`. `split` starts from
-- `{ nums := [], flags := [] }`, where Lean shares one `[]` between the two fields. vxlc gives
-- each field its own `[]`.

structure Both where
  nums : List UInt64
  flags : List Bool

@[noinline] def split : List (UInt64 ⊕ Bool) → Both
  | [] => { nums := [], flags := [] }
  | .inl n :: rest => let b := split rest; { b with nums := n :: b.nums }
  | .inr f :: rest => let b := split rest; { b with flags := f :: b.flags }

@[noinline] def sumNums : List UInt64 → UInt64
  | [] => 0
  | n :: ns => n + sumNums ns

@[noinline] def countFlags : List Bool → Nat
  | [] => 0
  | f :: fs => (if f then 1 else 0) + countFlags fs

def main : IO Unit := do
  let b := split [.inl 3, .inr true, .inl 4, .inr false, .inr true]
  IO.println (sumNums b.nums)
  IO.println (countFlags b.flags)
