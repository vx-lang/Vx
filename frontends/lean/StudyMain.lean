--===- StudyMain.lean - Vx Lean frontend -----------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The study of section 3.3 of the plan: how many functions of Init and Std the inference types.

For each function with a body at the mono phase, vxlc-study checks the body against the signature
of the function (`Vxlc/Specialize/Infer.lean`), and counts:

- the functions whose body agrees with the signature, with every type known,
- the functions with a variable of type `dyn`, which becomes a `DynVal`,
- the functions where the body and the signature disagree, by where the signature came from.

    vxlc-study [MODULE ...] [--examples N]

The modules are `Init` and `Std` when none is given.
-/
import Vxlc

open Lean Lean.Compiler.LCNF Vxlc.Specialize

/-- The kind of a name that Lean's compiler made, from its last part: `_closed_3` gives `_closed`.
A name that the user wrote gives `user`. -/
def kind (n : Name) : String :=
  match n with
  | .str _ s =>
    if s.startsWith "_" then
      let parts := s.splitOn "_" |>.filter (fun p => !p.isEmpty && !p.all Char.isDigit)
      "_" ++ "_".intercalate parts
    else "user"
  | .num p _ => kind p
  | .anonymous => "user"

def isLamName : Name → Bool
  | .str _ s => s.startsWith "_lam_"
  | _ => false

def bump (m : Std.HashMap String Nat) (k : String) : Std.HashMap String Nat :=
  m.alter k fun c => some (c.getD 0 + 1)

def printTable (title : String) (m : Std.HashMap String Nat) : IO Unit := do
  IO.println title
  let rows := m.toArray.qsort (fun a b => a.2 > b.2 || (a.2 == b.2 && a.1 < b.1))
  for (k, c) in rows[:30] do IO.println s!"    {c}\t{k}"

/-- The constants whose names are `n` or a prefix of it, such as `Array.map` for
`Array.map._redArg._lam_0`. -/
def namePrefixes : Name → List Name
  | .anonymous => []
  | n@(.str p _) | n@(.num p _) => n :: namePrefixes p

def isUnsafeName (env : Environment) (n : Name) : Bool :=
  (namePrefixes n).any fun p => match env.find? p with
    | some info => info.isUnsafe || (p.toString.splitOn "Unsafe").length > 1
    | none => false

partial def callsUnsafe (env : Environment) : Code .pure → Bool
  | .let decl k => (match decl.value with
      | .const c _ _ => isUnsafeName env c
      | _ => false) || callsUnsafe env k
  | .jp decl k | .fun decl k => callsUnsafe env decl.value || callsUnsafe env k
  | .cases c => c.alts.any (callsUnsafe env ·.getCode)
  | _ => false

/-- True when `d`, or the function it was made from, is `unsafe`, or when its body calls an
`unsafe` constant. Such code can convert between types with `unsafeCast`, which Lean erased by the
mono phase. -/
def touchesUnsafe (env : Environment) (d : Decl .pure) : Bool :=
  isUnsafeName env d.name || match d.value with
    | .code code => callsUnsafe env code
    | _ => false

/-- The kind of a mismatch site: `call List.map` gives `call`. -/
def siteKind (s : String) : String :=
  (s.splitOn " ").head!

unsafe def main (args : List String) : IO UInt32 := do
  initSearchPath (← Vxlc.Translate.findOwnSysroot)
  enableInitializersExecution
  let (mods, examples, fns) := Id.run do
    let mut mods := #[]
    let mut examples := 20
    let mut fns : Array Name := #[]
    let mut rest := args
    while !rest.isEmpty do
      match rest with
      | "--examples" :: n :: more => examples := n.toNat!; rest := more
      | "--fn" :: n :: more => fns := fns.push n.toName; rest := more
      | m :: more => mods := mods.push m.toName; rest := more
      | [] => rest := []
    return (if mods.isEmpty then #[`Init, `Std] else mods, examples, fns)
  let env ← importModules (mods.map ({ module := · })) {} (loadExts := true)
  let ctx : Core.Context := { fileName := "<study>", fileMap := default, maxHeartbeats := 0 }
  let act : CoreM Unit := do
    let env ← getEnv
    unless fns.isEmpty do
      for f in fns do
        let some d ← getMonoDecl? f | IO.println s!"{f} has no mono declaration"; continue
        IO.println s!"{← ppDecl' d .mono}"
        if let some b ← getBaseDecl? f then IO.println s!"base type: {b.type}"
        let ((r, st), _) ← ((checkFn d).run {}).run {}
        if let some (s, src) := st.schemes.find? f |>.join then
          IO.println s!"scheme [{src.name}]: {s.numVars} vars, {s.params} -> {s.ret}"
        for m in r.mismatches do IO.println s!"  {m.site}: {m.left} vs {m.right}"
        IO.println s!"  dyn variables: {r.dynVars}, free: {r.freeVars}, higher-kinded: {r.higherKinded}"
        IO.println s!"  dyn causes: {r.dynCauses.map (·.name)}, conversions: {r.conversions}"
      return
    let mut total := 0
    let mut concrete := 0
    let mut withDyn := 0
    let mut withFree := 0
    let mut withMismatch := 0
    let mut unsafeMismatch := 0
    let mut lamUseMismatch := 0
    let mut ctorElimMismatch := 0
    let mut appMismatch := 0
    let mut conversions := 0
    let mut convFns : Array (Nat × Name) := #[]
    let mut higherKinded := 0
    let mut hkFns := 0
    let mut casts := 0
    let mut unknown := 0
    let mut bySource : Std.HashMap String Nat := {}
    let mut mismatchBySource : Std.HashMap String Nat := {}
    let mut mismatchByKind : Std.HashMap String Nat := {}
    let mut mismatchBySite : Std.HashMap String Nat := {}
    let mut dynByKind : Std.HashMap String Nat := {}
    let mut dynByCause : Std.HashMap String Nat := {}
    let mut dynOnlyCause : Std.HashMap String Nat := {}
    let mut causeExamples : Std.HashMap String (Array Name) := {}
    let mut shown := #[]
    let mut st : InferState := {}
    for modIdx in [:env.header.moduleNames.size] do
      for d in monoExt.getModuleEntries env modIdx do
        let .code _ := d.value | continue
        total := total + 1
        let ((r, st'), _) ← ((checkFn d).run st).run {}
        st := st'
        let src := match r.source with | some s => s.name | none => "none"
        bySource := bump bySource src
        conversions := conversions + r.conversions
        if r.conversions > 0 then convFns := convFns.push (r.conversions, d.name)
        higherKinded := higherKinded + r.higherKinded
        if r.higherKinded > 0 then hkFns := hkFns + 1
        casts := casts + r.stats.casts
        unknown := unknown + r.stats.unknownCallees
        for m in r.mismatches do
          if m.site.startsWith "call " && isLamName (m.site.drop 5).toString.toName then
            lamUseMismatch := lamUseMismatch + 1
        if !r.mismatches.isEmpty && touchesUnsafe env d then
          unsafeMismatch := unsafeMismatch + 1
        else if !r.mismatches.isEmpty && (namePrefixes d.name).any (·.toString.endsWith ".ctorElim") then
          ctorElimMismatch := ctorElimMismatch + 1
        else if !r.mismatches.isEmpty && r.mismatches.any (·.underApp) then
          appMismatch := appMismatch + 1
        else if !r.mismatches.isEmpty then
          withMismatch := withMismatch + 1
          if shown.size < examples then
            let m := r.mismatches[0]!
            shown := shown.push s!"{d.name} [{src}]: {m.site}: {m.left} vs {m.right}"
          mismatchBySource := bump mismatchBySource src
          mismatchByKind := bump mismatchByKind (kind d.name)
          for m in r.mismatches do mismatchBySite := bump mismatchBySite (siteKind m.site)
        else if r.dynVars > 0 || r.higherKinded > 0 then
          withDyn := withDyn + 1
          dynByKind := bump dynByKind (kind d.name)
          for c in r.dynCauses do dynByCause := bump dynByCause c.name
          if r.higherKinded > 0 then dynByCause := bump dynByCause "type variable applied to a function on types"
          if r.dynCauses.size == 1 && r.higherKinded == 0 then
            dynOnlyCause := bump dynOnlyCause r.dynCauses[0]!.name
            let c := r.dynCauses[0]!.name
            if (causeExamples.getD c #[]).size < examples then
              causeExamples := causeExamples.insert c ((causeExamples.getD c #[]).push d.name)
        else if r.freeVars > 0 then withFree := withFree + 1
        else concrete := concrete + 1
    IO.println s!"functions with a body: {total}"
    IO.println s!"  every type known: {concrete}"
    IO.println s!"  a variable that nothing constrains, and no dyn: {withFree}"
    IO.println s!"  a variable of type dyn: {withDyn}"
    IO.println s!"  the body disagrees with the signature, in or near unsafe code: {unsafeMismatch}"
    IO.println s!"  the body disagrees with the signature, in a ctorElim: {ctorElimMismatch}"
    IO.println s!"  the body disagrees with the signature, inside `m α`: {appMismatch}"
    IO.println s!"  the body disagrees with the signature, other: {withMismatch}"
    IO.println s!"disagreements at a call of a lifted lambda: {lamUseMismatch}"
    IO.println s!"conversions between dyn and a known type: {conversions}"
    IO.println s!"type variables applied to a function on types: {higherKinded}, in {hkFns} functions"
    IO.println s!"lcCast calls: {casts}"
    IO.println s!"calls of a function with no signature yet: {unknown}"
    printTable "where the signatures came from:" bySource
    printTable "disagreements, by where the signature came from:" mismatchBySource
    printTable "disagreements, by the kind of function:" mismatchByKind
    printTable "disagreements, by what the code did there:" mismatchBySite
    printTable "functions with dyn, by the kind of function:" dynByKind
    printTable "functions with dyn, by cause (a function can have several):" dynByCause
    printTable "functions with dyn, with only one cause:" dynOnlyCause
    for (c, ns) in causeExamples do
      IO.println s!"examples with only the cause '{c}':"
      for n in ns do IO.println s!"    {n}"
    IO.println s!"functions with the most conversions ({convFns.size} functions have one):"
    for (c, n) in (convFns.qsort (fun a b => a.1 > b.1))[:15] do IO.println s!"    {c}\t{n}"
    IO.println "examples of disagreements:"
    for s in shown do IO.println s!"    {s}"
  match ← (act.run ctx { env }).toBaseIO with
  | .ok _ => return 0
  | .error (.error _ msg) => IO.eprintln (← msg.toString); return 1
  | .error (.internal id _) => IO.eprintln s!"internal error {(← id.getName).toString}"; return 1
