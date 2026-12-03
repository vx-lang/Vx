--===- Build.lean - Vx Lean frontend ---------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Writes the Vx of a module, formats it with `vx-format`, and calls `vxc` to build a program.

The tools are found from the place of the vxlc binary, as `vxc` finds `stdlib/`
(`src/module_loader.rs`): first beside the binary, as in an installed toolchain, and then in the
source tree that the binary was built in. `--vxc PATH` names `vxc` itself.

A `vxc` without `--action emit-exe` builds an object file instead, and vxlc links it with `clang`
as `run-jit` does (`src/jit.rs`). This is a workaround until every `vxc` has `emit-exe`.
-/
import Vxlc.IR.VxAST
import Vxlc.Emit.PrintVx

namespace Vxlc.Build
open System (FilePath)

/-- The file that holds the generated program, in the directory of the Vx source. -/
def mainFile : String := "main.vx"

/-- The options that vxlc passes on to `vxc`. -/
structure VxcOptions where
  /-- `-O<n>` -/
  optLevel : Option Nat := none
  /-- `-j <n>` -/
  jobs : Option Nat := none
  deriving Repr

/-- The tools and the runtime that a build needs. -/
structure Tools where
  vxc : FilePath
  vxFormat : FilePath
  /-- The directory that holds the runtime packages `lean_core` and `lean_trusted`. -/
  runtime : FilePath
  /-- True when `vxc` has `--action emit-exe`. When it is false, vxlc links the program. -/
  emitExe : Bool

/-- The `frontends/lean` directory of the source tree. Lake puts the binary in
`frontends/lean/.lake/build/bin`. -/
private def sourceTreeOf (appDir : FilePath) : FilePath :=
  appDir / ".." / ".." / ".."

private def firstFile (candidates : List FilePath) : IO (Option FilePath) := do
  for c in candidates do
    if ← c.pathExists then
      if !(← c.isDir) then return some c
  return none

/-- The first directory that holds the runtime package `lean_core`. -/
private def firstRuntime (candidates : List FilePath) : IO (Option FilePath) := do
  for c in candidates do
    if ← (c / "lean_core").isDir then return some c
  return none

/-- Find `vxc`, `vx-format` and the runtime. `vx-format` is the one beside `vxc`, so the two come
from the same build. -/
def findTools (vxcOverride : Option FilePath) : IO Tools := do
  let app ← IO.appPath
  let appDir := app.parent.getD "."
  let frontend := sourceTreeOf appDir
  let repo := frontend / ".." / ".."
  let vxcCandidates := match vxcOverride with
    | some path => [path]
    | none =>
      [appDir / "vxc", repo / "target" / "release" / "vxc", repo / "target" / "debug" / "vxc"]
  let some vxc ← firstFile vxcCandidates
    | throw <| IO.userError <|
        s!"vxlc: cannot find vxc. It looked for {", ".intercalate (vxcCandidates.map toString)}. " ++
        "Build it with `cargo build --release --bin vxc`, or name it with --vxc PATH."
  let vxcDir := vxc.parent.getD "."
  let formatPath := vxcDir / "vx-format"
  let some vxFormat ← firstFile [formatPath]
    | throw <| IO.userError <|
        s!"vxlc: cannot find vx-format beside vxc, at {formatPath}. " ++
        "Build it with `cargo build --release --bin vx-format`."
  let runtimeCandidates := [appDir / ".." / "runtime", frontend / "runtime"]
  let some runtime ← firstRuntime runtimeCandidates
    | throw <| IO.userError <|
        s!"vxlc: cannot find the runtime. It looked for " ++
        s!"{", ".intercalate (runtimeCandidates.map toString)}."
  let help ← IO.Process.output { cmd := vxc.toString, args := #["--help"] }
  let emitExe := (help.stdout.splitOn "emit-exe").length > 1
  return { vxc, vxFormat, runtime, emitExe }

/-- Run a tool. Answers its exit code, and its standard output and error together. -/
private def run (cmd : FilePath) (args : Array String) : IO (UInt32 × String) := do
  let out ← IO.Process.output { cmd := cmd.toString, args }
  return (out.exitCode, out.stdout ++ out.stderr)

/-- The tool that the environment variable `var` names, or else `name`, found on the `PATH`. -/
private def toolFromEnv (var name : String) : IO String := do
  return (← IO.getEnv var).getD name

/-- The file name of a shared library on this system, such as `libvx_std_core.dylib`. -/
private def sharedLibrary (name : String) : String :=
  s!"lib{name}{if System.Platform.isOSX then ".dylib" else ".so"}"

/-- Link the object file `obj` into the program `out`, with the libraries that `run-jit` links.
A Lean program has no `spawn on` and no half-precision floats, so it needs no dispatch library
and no MLIR shims. Answers the exit code of `clang`, and its output. -/
def linkObject (tools : Tools) (obj out : FilePath) : IO (UInt32 × String) := do
  let llvmConfig ← toolFromEnv "LLVM_CONFIG_PATH" "llvm-config"
  let libdirOut ← IO.Process.output { cmd := llvmConfig, args := #["--libdir"] }
  if libdirOut.exitCode != 0 then
    return (libdirOut.exitCode, s!"vxlc: `{llvmConfig} --libdir` failed.\n{libdirOut.stderr}")
  let llvmLib := libdirOut.stdout.trimAscii.toString
  -- `vxc` looks for its runtime in the same places (`runtime_library_path` in `src/jit.rs`).
  let vxcDir := tools.vxc.parent.getD "."
  let named := match ← IO.getEnv "VX_RUNTIME_LIB_DIR" with
    | some dir => [FilePath.mk dir]
    | none => []
  let runtimeCandidates := (named ++ [vxcDir / ".." / "lib", vxcDir]).map
    (· / sharedLibrary "vx_std_core")
  let some runtimeLib ← firstFile runtimeCandidates
    | return (1, s!"vxlc: cannot find the Vx runtime library. It looked for " ++
        s!"{", ".intercalate (runtimeCandidates.map toString)}. " ++
        "Build it with `cargo build --release`.")
  let mut args := #[s!"-Wl,-rpath,{llvmLib}",
    s!"-Wl,-rpath,{(runtimeLib.parent.getD ".").toString}",
    obj.toString, "-o", out.toString,
    s!"{llvmLib}/{sharedLibrary "mlir_c_runner_utils"}",
    s!"{llvmLib}/{sharedLibrary "mlir_runner_utils"}",
    runtimeLib.toString]
  if System.Platform.isLinux then args := args.push "-Wl,--allow-shlib-undefined"
  args := args.push "-lm"
  run (← toolFromEnv "CLANG_PATH" "clang") args

/-- Write the module to `dir/main.vx`, and format it with `vx-format`. Answers the file. A
failure of `vx-format` is a bug in vxlc: the printer wrote Vx that does not parse. -/
def writeVx (tools : Tools) (m : IR.Module) (dir : FilePath) : IO FilePath := do
  IO.FS.createDirAll dir
  let file := dir / mainFile
  IO.FS.writeFile file (Emit.printModule m)
  let (code, output) ← run tools.vxFormat #[file.toString]
  if code != 0 then
    throw <| IO.userError <|
      s!"vxlc: vx-format failed on {file}. This is a bug in vxlc: it wrote Vx that does " ++
      s!"not parse.\n{output}"
  return file

/-- The arguments of `vxc` that build the program in `source` into `out`: a program when `vxc`
has `emit-exe`, and an object file when it does not. -/
def vxcArgs (tools : Tools) (opts : VxcOptions) (source out : FilePath) : Array String := Id.run do
  let mut args := #["--action", if tools.emitExe then "emit-exe" else "emit-obj"]
  if let some n := opts.optLevel then args := args.push s!"-O{n}"
  if let some n := opts.jobs then args := args.append #["-j", toString n]
  for pkg in ["lean_core", "lean_trusted"] do
    args := args.append #["--package", s!"{pkg}={tools.runtime / pkg}"]
  -- Only `lean_trusted` may hold trusted code (#4510).
  args := args.append #["--no-trusted-code", "lean_core"]
  return args.append #[source.toString, "-o", out.toString]

/-- Write the module to a new temporary directory, and build it with `vxc` into `out`. The
directory is removed when `vxc` succeeds. When `vxc` fails, vxlc keeps it and names it, so that
the reader can look at the Vx. Answers vxlc's exit code. -/
def buildProgram (tools : Tools) (opts : VxcOptions) (m : IR.Module) (out : FilePath) :
    IO UInt32 := do
  let dir ← IO.FS.createTempDir
  let source ← writeVx tools m dir
  let target := if tools.emitExe then out else dir / "main.o"
  let (code, output) ← run tools.vxc (vxcArgs tools opts source target)
  if code != 0 then
    IO.eprint output
    IO.eprintln s!"vxlc: vxc failed. The Vx source is in {dir}"
    return 1
  if !tools.emitExe then
    let (code, output) ← linkObject tools target out
    if code != 0 then
      IO.eprint output
      IO.eprintln s!"vxlc: the link failed. The Vx source and the object file are in {dir}"
      return 1
  IO.FS.removeDirAll dir
  return 0

end Vxlc.Build
