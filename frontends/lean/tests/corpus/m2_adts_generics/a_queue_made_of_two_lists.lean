--===- a_queue_made_of_two_lists.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A queue of `α` made of two lists: new values go on the back list, and `pop` takes from the
-- front list. When the front list is empty, `pop` reverses the back list.

structure Queue (α : Type) where
  front : List α
  back : List α

@[noinline] def push {α : Type} (q : Queue α) (x : α) : Queue α := { q with back := x :: q.back }

@[noinline] def rev {α : Type} : List α → List α → List α
  | [], acc => acc
  | x :: xs, acc => rev xs (x :: acc)

@[noinline] def pop {α : Type} (q : Queue α) : Option (α × Queue α) :=
  match q.front with
  | x :: f => some (x, { q with front := f })
  | [] =>
    match rev q.back [] with
    | [] => none
    | x :: f => some (x, { front := f, back := [] })

@[noinline] def drain (fuel : Nat) (q : Queue UInt64) (acc : UInt64) : UInt64 :=
  match fuel with
  | 0 => acc
  | fuel + 1 =>
    match pop q with
    | none => acc
    | some (x, q) => drain fuel q (acc * 10 + x)

def main : IO Unit := do
  let q := push (push (push { front := [], back := [] } 1) 2) 3
  IO.println (drain 10 q 0)
  let q := match pop q with
    | some (_, q) => push q 4
    | none => q
  IO.println (drain 10 q 0)
