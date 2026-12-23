--===- a_stack_machine.lean - Vx Lean frontend -*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- A small stack machine. A program is a list of instructions, and the stack is a list of
-- `UInt64`. `run` executes each instruction in turn.

inductive Instr where
  | push (n : UInt64)
  | add
  | mul
  | dup
  | swap

@[noinline] def step : Instr → List UInt64 → List UInt64
  | .push n, s => n :: s
  | .add, a :: b :: s => (a + b) :: s
  | .mul, a :: b :: s => (a * b) :: s
  | .dup, a :: s => a :: a :: s
  | .swap, a :: b :: s => b :: a :: s
  | _, s => s

@[noinline] def run : List Instr → List UInt64 → List UInt64
  | [], s => s
  | i :: is, s => run is (step i s)

@[noinline] def top : List UInt64 → UInt64
  | [] => 0
  | x :: _ => x

def main : IO Unit := do
  IO.println (top (run [.push 3, .push 4, .add, .dup, .mul] []))
  IO.println (top (run [.push 2, .push 10, .swap, .push 5, .mul, .add] []))
