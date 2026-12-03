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

def main (args : List String) : IO UInt32 :=
  Cli.withConfig "vxlc" usage args fun _ input _ => do
    unless ← System.FilePath.pathExists input do
      throw <| IO.userError s!"vxlc: {input} does not exist"
    -- The translation of Lean code starts with #4508. Until then, `vxlc-fixture` builds
    -- programs from syntax trees written by hand.
    throw <| IO.userError <|
      s!"vxlc: cannot translate {input}: vxlc does not translate Lean code yet. #4508 adds " ++
      "functions on integers, floats, structures and enums."
