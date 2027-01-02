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
the form after its `mono` phase (`getMonoDecl?`). Pass 2 (`Vxlc/Specialize/Pass.lean`) makes a
copy of each function for each list of concrete types that the program uses. vxlc starts at
`main`, and translates each copy that a translated function calls.
-/
import Vxlc.Translate.Code

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF
open Vxlc.IR hiding Expr Ident Param

/-- Translate the program, from `main`. -/
def translateProgram : TransM Vxlc.IR.Module := do
  unless (← getMonoDecl? `main).isSome do throwError "vxlc: the program has no main function"
  let pass2 ← Vxlc.Specialize.specializeProgram
  modify fun s => { s with copies := pass2.decls, failedCopies := pass2.failed }
  -- `VXLC_DUMP=1` prints the copies, and the Lean code of each copy that pass 2 could not make.
  if (← IO.getEnv "VXLC_DUMP").isSome then
    for (_, d) in pass2.decls do IO.eprintln s!"{← ppDecl' d .mono}"
    for (n, msg) in pass2.failed do
      IO.eprintln s!"-- no copy {n}: {msg}"
      if let some d ← getMonoDecl? n then IO.eprintln s!"{← ppDecl' d .mono}"
      for c in Vxlc.Specialize.calledFunctions n (← getMonoDecl? n) do
        if let some s ← Vxlc.Specialize.schemeText c then IO.eprintln s!"--   {c} : {s}"
  let some main ← getDecl? `main
    | throwError "vxlc: the program has no main function"
  modify fun s => { s with seen := s.seen.insert `main }
  lowerFn main
  repeat
    let st ← get
    let some n := st.queue.back? | break
    set { st with queue := st.queue.pop }
    let some decl ← getDecl? n
      | throwError s!"vxlc: {n} has no compiled form. This is a bug in vxlc."
    lowerFn decl
  declareClosures
  unless (← get).queue.isEmpty do
    throwError "vxlc: the closure enums need a function that vxlc did not translate. This is a bug \
      in vxlc."
  declareDynVal
  let st ← get
  let before (a b : Nat × String) : Bool := a.1 < b.1 || (a.1 == b.1 && a.2 < b.2)
  let items := st.items.qsort (fun a b => before a.1 b.1) |>.map (·.2)
  let modules := st.runtime.toList.map toString |>.toArray.qsort (· < ·)
  let trusted := st.trusted.toList.map toString |>.toArray.qsort (· < ·)
  let imports ← modules.toList.mapM fun m => do return [← ident "lean_core", ← ident m]
  let imports := imports ++ (← trusted.toList.mapM fun m => do
    return [← ident "lean_trusted", ← ident m])
  let mem := [← ident "core", ← ident "mem"]
  let imports := if st.dropUsed then imports ++ [mem] else imports
  return { imports, items := items.toList }

/-- The directory of the Lean toolchain that vxlc was built with. `LEAN_SYSROOT` can name it.
Otherwise elan picks the `lean` of the current directory, so vxlc asks elan for its own version.
vxlc must not load the `.olean` files of another Lean version. -/
def findOwnSysroot : IO System.FilePath := do
  let sysroot ← match ← IO.getEnv "LEAN_SYSROOT" with
    | some root => pure root
    | none =>
      let toolchain := s!"leanprover/lean4:v{Lean.versionString}"
      let out ← IO.Process.run { cmd := "lean", args := #["--print-prefix"],
                                 env := #[("ELAN_TOOLCHAIN", some toolchain)] }
      pure out.trimAscii.copy
  let lean := (System.FilePath.mk sysroot) / "bin" / "lean"
  let hash := (← IO.Process.run { cmd := lean.toString, args := #["--githash"] }).trimAscii.copy
  unless hash == Lean.githash do
    throw <| IO.userError s!"vxlc: {lean} is Lean commit {hash}, but vxlc was built with Lean \
      {Lean.versionString} (commit {Lean.githash}). Install that version with elan, or set \
      LEAN_SYSROOT to its directory."
  return sysroot

/-- Run Lean's frontend on `file`, and translate the program in it. Lean's messages, such as
errors in the file, go to standard output, as `lean` writes them. -/
unsafe def translateFile (file : System.FilePath) (countAllocations : Bool := false) :
    IO Vxlc.IR.Module := do
  initSearchPath (← findOwnSysroot)
  enableInitializersExecution
  let input ← IO.FS.readFile file
  let some env ← Elab.runFrontend input {} file.toString `Main
    | throw <| IO.userError s!"vxlc: Lean found errors in {file}"
  let ctx : Core.Context := { fileName := file.toString, fileMap := default }
  let act : CoreM Vxlc.IR.Module := do
    let (m, _) ← translateProgram.run { countAllocations }
    return m
  match ← (act.run ctx { env }).toBaseIO with
  | .ok (m, _) => return m
  | .error (.error _ msg) => throw <| IO.userError (← msg.toString)
  | .error (.internal id _) =>
    throw <| IO.userError s!"vxlc: internal error {(← id.getName).toString}"

end Vxlc.Translate
