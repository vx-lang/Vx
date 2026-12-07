--===- SyntaxSamplesMain.lean - Vx Lean frontend ---------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
import Vxlc

open Vxlc

def usage : String :=
  "usage: vxlc-syntax-samples FILE          write a Vx file that uses every constructor of the\n" ++
  "                                         syntax tree\n" ++
  "       vxlc-syntax-samples --reserved-words  print the words that cannot be a Vx name"

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--reserved-words"] =>
    IO.println ("\n".intercalate IR.reservedWords)
    return 0
  | [file] =>
    let m ← match SyntaxSamples.module with
      | .ok m => pure m
      | .error e => throw <| IO.userError s!"vxlc-syntax-samples: a sample is wrong: {e}"
    let missing := SyntaxSamples.missing m
    let wrong := SyntaxSamples.wrongRefusals
    for ctor in missing do
      IO.eprintln s!"vxlc-syntax-samples: no sample uses the constructor {ctor}. Add one to \
        Vxlc/SyntaxSamples.lean."
    for w in wrong do
      IO.eprintln s!"vxlc-syntax-samples: {w}"
    IO.FS.writeFile file (Emit.printModule m)
    return if missing.isEmpty && wrong.isEmpty then 0 else 1
  | _ =>
    IO.eprintln usage
    return 2
