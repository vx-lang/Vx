--===- Fixtures.lean - Vx Lean frontend ------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Syntax trees written by hand. They test the printer and the build before vxlc translates Lean
code (#4508). Each one matches a test in `tests/corpus/m0_runner/`.
-/
import Vxlc.IR.VxAST

namespace Vxlc.Fixtures
open Vxlc.IR

private def ident (s : String) : Except String Ident :=
  match Ident.ofString? s with
  | some i => .ok i
  | none => .error s!"'{s}' is not a Vx name"

private def u64 (v : Nat) : Except String Expr :=
  match IntLit.of? .u64 v with
  | some l => .ok (.lit (.int l))
  | none => .error s!"{v} does not fit in a u64"

private def text (s : String) : Except String FmtPart :=
  match Text.ofString? s with
  | some t => .ok (.text t)
  | none => .error s!"a Vx string cannot hold {repr s}"

/-- An iterative Fibonacci on `u64`, as `tests/corpus/m0_runner/fib.lean` computes it. `main`
prints `fib 10`, `fib second` and `fib 100`, writes `done` to standard error, and returns 3.
`fib 100` does not fit in a `u64`, so it checks that `u64` arithmetic wraps as Lean's `UInt64`
does. -/
def fibModule (second : Nat) : Except String Module := do
  let fib ← ident "fib"
  let n ← ident "n"
  let a ← ident "a"
  let b ← ident "b"
  let i ← ident "i"
  let t ← ident "t"
  let u64Ty := Ty.int .u64
  let fibFn : FnDecl := {
    name := fib
    params := [{ name := n, ty := u64Ty }]
    ret := .value u64Ty
    body := [
      .letDecl true a u64Ty (← u64 0),
      .letDecl true b u64Ty (← u64 1),
      .letDecl true i u64Ty (← u64 0),
      .whileLoop (.binary .lt (.var i) (.var n)) [
        .letDecl false t u64Ty (.binary .add (.var a) (.var b)),
        .assign (.var a) (.var b),
        .assign (.var b) (.var t),
        .assign (.var i) (.binary .add (.var i) (← u64 1))
      ],
      .ret (some (.var a))
    ]
  }
  let printFib (k : Nat) : Except String Stmt := do
    return .print .stdout true [.value (.call fib [← u64 k])]
  let three ← match IntLit.of? .i32 3 with
    | some l => pure (Expr.lit (.int l))
    | none => throw "3 does not fit in an i32"
  let mainFn : FnDecl := {
    name := ← ident "main"
    params := []
    ret := .value (.int .i32)
    body := [
      ← printFib 10,
      ← printFib second,
      ← printFib 100,
      .print .stderr true [← text "done"],
      .ret (some three)
    ]
  }
  return { imports := [], items := [.fn fibFn, .fn mainFn] }

/-- The fixtures by name. -/
def all : List (String × Except String Module) :=
  [ ("fib", fibModule 90),
    -- Prints `fib 91` where the Lean program prints `fib 90`, so the runner must report a
    -- difference.
    ("fib_wrong_number", fibModule 91) ]

def find? (name : String) : Option (Except String Module) :=
  (all.find? (·.1 == name)).map (·.2)

end Vxlc.Fixtures
