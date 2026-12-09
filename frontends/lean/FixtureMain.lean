--===- FixtureMain.lean - Vx Lean frontend ---------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
import Vxlc

open Vxlc

def usage : String :=
  "usage: vxlc-fixture [-O<n>] [-j <n>] [--vxc PATH] NAME -o PROGRAM\n" ++
  "       vxlc-fixture --emit-vx [--vxc PATH] NAME -o DIR\n\n" ++
  "Builds the program of a syntax tree written by hand. The names are: " ++
  ", ".intercalate (Fixtures.all.map (·.1)) ++ "."

def main (args : List String) : IO UInt32 :=
  Cli.withConfig "vxlc-fixture" usage args fun cfg name output => do
    let some built := Fixtures.find? name
      | throw <| IO.userError s!"vxlc-fixture: no fixture named '{name}'\n{usage}"
    let m ← match built with
      | .ok m => pure m
      | .error e => throw <| IO.userError s!"vxlc-fixture: the fixture '{name}' is wrong: {e}"
    let tools ← Build.findTools cfg.vxc
    if cfg.emitVx then
      let file ← Build.writeVx tools m output
      IO.println s!"wrote {file}"
      return 0
    Build.buildProgram tools cfg.vxcOptions m output
