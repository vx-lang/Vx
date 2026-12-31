--===- Cli.lean - Vx Lean frontend -----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The command line of `vxlc` and `vxlc-fixture`:

    vxlc [-O<n>] [-j <n>] [--vxc PATH] [--count-allocations] INPUT -o PROGRAM
    vxlc --emit-vx [--vxc PATH] [--count-allocations] INPUT -o DIR

The first form builds a program. The second writes the Vx source to `DIR`, and stops. With
`--count-allocations`, the program prints `vxlc allocations: N` to standard error at the end of
`main`, where N is the number of cells that it allocated.
-/
import Vxlc.Build

namespace Vxlc.Cli
open System (FilePath)

structure Config where
  emitVx : Bool := false
  /-- `--count-allocations`: `main` prints the number of allocated cells to standard error at its
  end. The test runner reads it. -/
  countAllocations : Bool := false
  input : Option String := none
  output : Option FilePath := none
  vxc : Option FilePath := none
  vxcOptions : Build.VxcOptions := {}
  help : Bool := false

private def parseNat (flag value : String) : Except String Nat :=
  match value.toNat? with
  | some n => .ok n
  | none => .error s!"{flag} needs a number, not '{value}'"

/-- Read the arguments. Each option is given once, and there is one input. -/
partial def parse (args : List String) (cfg : Config := {}) : Except String Config :=
  match args with
  | [] => .ok cfg
  | "--help" :: rest | "-h" :: rest => parse rest { cfg with help := true }
  | "--emit-vx" :: rest => parse rest { cfg with emitVx := true }
  | "--count-allocations" :: rest => parse rest { cfg with countAllocations := true }
  | "-o" :: path :: rest => parse rest { cfg with output := some path }
  | "--vxc" :: path :: rest => parse rest { cfg with vxc := some path }
  | "-j" :: n :: rest => do
    let n ← parseNat "-j" n
    parse rest { cfg with vxcOptions := { cfg.vxcOptions with jobs := some n } }
  | ["-o"] | ["--vxc"] | ["-j"] => .error s!"{args.head!} needs a value"
  | arg :: rest =>
    if arg.startsWith "-O" then do
      -- `-O` alone is `-O3`, as in `vxc`.
      let level ← if arg == "-O" then pure 3 else parseNat "-O" (arg.drop 2).toString
      if level > 3 then throw s!"-O takes 0 to 3, not {level}"
      parse rest { cfg with vxcOptions := { cfg.vxcOptions with optLevel := some level } }
    else if arg.startsWith "-j" && arg.length > 2 then do
      let n ← parseNat "-j" (arg.drop 2).toString
      parse rest { cfg with vxcOptions := { cfg.vxcOptions with jobs := some n } }
    else if arg.startsWith "-" then
      .error s!"unknown option '{arg}'"
    else match cfg.input with
      | none => parse rest { cfg with input := some arg }
      | some first => .error s!"one input only, but got '{first}' and '{arg}'"

/-- Run `act` on the parsed configuration, after the checks that every command shares. Prints
`usage` for `--help`, and an error for a missing input or output. Returns the exit code. -/
def withConfig (name usage : String) (args : List String)
    (act : Config → String → FilePath → IO UInt32) : IO UInt32 := do
  match parse args with
  | .error e =>
    IO.eprintln s!"{name}: {e}\n{usage}"
    return 2
  | .ok cfg =>
    if cfg.help then
      IO.println usage
      return 0
    let some input := cfg.input
      | IO.eprintln s!"{name}: no input\n{usage}"; return 2
    let some output := cfg.output
      | IO.eprintln s!"{name}: no output: give it with -o\n{usage}"; return 2
    try
      act cfg input output
    catch e =>
      IO.eprintln e
      return 1

end Vxlc.Cli
