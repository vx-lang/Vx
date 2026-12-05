--===- Program.lean - Vx Lean frontend -------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Reads a Lean program and translates it into one Vx module.

vxlc runs Lean's frontend on the file, as `lean` does. Lean's compiler then holds each function in
the form after its `mono` phase (`getMonoDecl?`). vxlc starts at `main`, and translates each
function that a translated function calls.
-/
import Vxlc.Translate.Code

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.IR hiding Expr Ident Param

/-- Translate the program, from `main`. -/
def translateProgram : TransM Vxlc.IR.Module := do
  let some main ← getMonoDecl? `main
    | throwError "vxlc: the program has no main function"
  modify fun s => { s with seen := s.seen.insert `main }
  lowerFn main
  repeat
    let st ← get
    let some n := st.queue.back? | break
    set { st with queue := st.queue.pop }
    let some decl ← getMonoDecl? n
      | throwError s!"vxlc: {n} has no compiled form. This is a bug in vxlc."
    lowerFn decl
  let st ← get
  let before (a b : Nat × String) : Bool := a.1 < b.1 || (a.1 == b.1 && a.2 < b.2)
  let items := st.items.qsort (fun a b => before a.1 b.1) |>.map (·.2)
  let imports ← if st.usesPrim then pure [[← ident "lean_core", ← ident "prim"]] else pure []
  return { imports, items := items.toList }

/-- Run Lean's frontend on `file`, and translate the program in it. Lean's messages, such as
errors in the file, go to standard output, as `lean` writes them. -/
unsafe def translateFile (file : System.FilePath) : IO Vxlc.IR.Module := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let input ← IO.FS.readFile file
  let some env ← Elab.runFrontend input {} file.toString `Main
    | throw <| IO.userError s!"vxlc: Lean found errors in {file}"
  let ctx : Core.Context := { fileName := file.toString, fileMap := default }
  let act : CoreM Vxlc.IR.Module := do
    let (m, _) ← translateProgram.run {}
    return m
  match ← (act.run ctx { env }).toBaseIO with
  | .ok (m, _) => return m
  | .error (.error _ msg) => throw <| IO.userError (← msg.toString)
  | .error (.internal id _) =>
    throw <| IO.userError s!"vxlc: internal error {(← id.getName).toString}"

end Vxlc.Translate
