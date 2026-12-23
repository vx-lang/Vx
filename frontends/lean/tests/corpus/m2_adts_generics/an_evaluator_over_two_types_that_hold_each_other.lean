--===- an_evaluator_over_two_types_that_hold_each_other.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- An evaluator over two inductive types that hold each other: an expression can hold a list of
-- arguments, and the list holds expressions. vxlc finds that both types are recursive.

mutual
inductive Term where
  | num (n : UInt64)
  | add (args : Args)
  | mul (args : Args)
  | neg (t : Term)

inductive Args where
  | none
  | more (t : Term) (rest : Args)
end

mutual
@[noinline] def eval : Term → Int
  | .num n => n.toNat
  | .add as => sum as
  | .mul as => prod as
  | .neg t => - eval t

@[noinline] def sum : Args → Int
  | .none => 0
  | .more t rest => eval t + sum rest

@[noinline] def prod : Args → Int
  | .none => 1
  | .more t rest => eval t * prod rest
end

@[noinline] def two (a b : Term) : Args := .more a (.more b .none)

def main : IO Unit := do
  IO.println (eval (.num 7))
  IO.println (eval (.add (two (.num 2) (.num 3))))
  IO.println (eval (.mul (two (.neg (.num 4)) (.add (two (.num 5) (.num 6))))))
  IO.println (eval (.neg (.mul (two (.num 1000000000000) (.num 1000000000000)))))
