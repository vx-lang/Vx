--===- Main.lean - Vx Lean frontend ----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
import Vxlc

open Vxlc

def usage : String :=
  "usage: vxlc [-O<n>] [-j <n>] [--vxc PATH] Main.lean -o PROGRAM\n" ++
  "       vxlc --emit-vx [--vxc PATH] Main.lean -o DIR\n\n" ++
  "The first form builds a program. The second writes the Vx source to DIR, and stops."

-- `unsafe` because Lean's frontend runs the initializers of the modules that it imports.
unsafe def main (args : List String) : IO UInt32 :=
  Cli.withConfig "vxlc" usage args fun cfg input output => do
    unless ← System.FilePath.pathExists input do
      throw <| IO.userError s!"vxlc: {input} does not exist"
    let m ← Translate.translateFile input
    let tools ← Build.findTools cfg.vxc
    if cfg.emitVx then
      discard <| Build.writeVx tools m output
      return 0
    Build.buildProgram tools cfg.vxcOptions m output
