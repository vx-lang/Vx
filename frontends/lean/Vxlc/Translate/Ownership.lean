--===- Ownership.lean - Vx Lean frontend ----------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Which parameters a function only borrows, and where a function can reuse a cell (sections 3.2
and 4.1 of the plan). Lean decides both in its passes `InferBorrow` and `ResetReuse`, but they
work on untyped code. So vxlc makes the same decisions on its typed code here, and `Code.lean`
uses them.

**Reuse.** A `cases` on a list takes a cell apart. When the same branch builds a cell of the same
constructor and type, and no other code uses the old list, the new cell can use the old block.
`Code.lean` then moves the fields out of the old cell, keeps its block as an `EmptyCell`, and
fills it at the new cell.

**Borrowed parameters.** A function borrows a parameter that it never gives away. Its Vx type is
`&T`, and a caller passes it with no clone. The function gives a parameter away when it returns
it, puts it in a constructor or a closure, passes it to a parameter that is not borrowed, jumps
with it to a join point, or reuses its cell. Like Lean's `InferBorrow`, each parameter starts as
borrowed, and these uses make it owned.

- A function with a loop owns all its parameters. A Vx loop cannot walk a list through a
  reference, because vxc does not let a reference outlive the block of its source.
- Only a parameter whose Vx type needs `clone()` can be borrowed. Every other one is copied.
- Two functions can call each other. While vxlc finds the parameters of one, it takes those of
  the other as borrowed. If the other turns out to own a parameter, the call passes a clone. So
  the choice changes the cost, but never the meaning.
-/
import Vxlc.Translate.Loops
import Vxlc.Translate.Types

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF

/-- True when `c` builds a value of the constructor `ctor` of the Lean type `ty`, with all its
arguments. The body of a join point does not count: it becomes a helper function of its own. -/
partial def buildsCtor (ctor : Name) (ty : Expr) (c : Code .pure) : CoreM Bool := do
  match c with
  | .let d k =>
    if let .const n _ args := d.value then
      if n == ctor && d.type == ty then
        if let some (.ctorInfo info) := (← getEnv).find? n then
          if args.size == info.numParams + info.numFields then return true
    buildsCtor ctor ty k
  | .jp _ k | .fun _ k _ => buildsCtor ctor ty k
  | .cases cs => cs.alts.anyM fun alt => buildsCtor ctor ty alt.getCode
  | .jmp .. | .return _ | .unreach _ => return false

/-- True when a branch of the `cases` builds a value of its own constructor again. Then the
branch can reuse the cell of the value that it takes apart. `ty` is the type of that value. -/
def reusesCell (cs : Cases .pure) (ty : Expr) : CoreM Bool :=
  cs.alts.anyM fun
    | .alt ctor _ code => buildsCtor ctor ty code
    | .default _ => pure false

/-- The variables in `args`. -/
private def argVars (args : Array (Arg .pure)) : Array FVarId :=
  args.filterMap fun | .fvar x => some x | _ => none

/-- True when the Vx type of `t` is `Nat` or `Int`. A function that Lean writes in C borrows
these, and copies every other argument. -/
private def isNatOrInt (t : Expr) : Bool :=
  t.isConstOf ``Nat || t.isConstOf ``Int

mutual

/-- For each parameter of `fn`, true when `fn` only borrows it. -/
partial def borrowedParams (fn : Name) : TransM (Array Bool) := do
  if let some known := (← get).borrowed.find? fn then return known
  let some decl ← peekDecl? fn | return #[]
  -- A call back into a function that vxlc is looking at now. See the header.
  if (← get).borrowsInProgress.contains fn then return decl.params.map fun _ => true
  let .code body := decl.value | return decl.params.map fun _ => false
  modify fun s => { s with borrowsInProgress := s.borrowsInProgress.insert fn }
  let mut candidates := #[]
  for p in decl.params do
    candidates := candidates.push <| ← match ← lowerType fn p.type with
      | some ty => needsClone ty
      | none => pure false
  let group ← tailCallGroup fn
  let info := loopInfo group body
  let loops := fn == `main || group.size > 1 || info.loops || !info.states.isEmpty
  let given ← if loops then pure {} else givenAway decl body
  let result := (decl.params.zip candidates).map fun (p, c) =>
    c && !loops && !given.contains p.fvarId
  modify fun s => { s with borrowed := s.borrowed.insert fn result,
                           borrowsInProgress := s.borrowsInProgress.erase fn }
  return result

/-- The parameters of `decl` that its body `c` gives away. -/
partial def givenAway (decl : Decl .pure) (c : Code .pure) : TransM (Std.HashSet FVarId) := do
  let types : Std.HashMap FVarId Expr :=
    decl.params.foldl (fun m p => m.insert p.fvarId p.type) {}
  go types c {}
where
  go (types : Std.HashMap FVarId Expr) (c : Code .pure) (acc : Std.HashSet FVarId) :
      TransM (Std.HashSet FVarId) := do
    match c with
    | .let d k => go types k (← letUses d.value acc)
    | .jp d k => go types k (← go types d.value acc)
    | .fun _ k _ => go types k acc
    | .jmp _ args => return acc.insertMany (argVars args)
    | .return x => return acc.insert x
    | .unreach _ => return acc
    | .cases cs =>
      let mut acc := acc
      if let some ty := types[cs.discr]? then
        if ← reusesCell cs ty then acc := acc.insert cs.discr
      for alt in cs.alts do acc ← go types alt.getCode acc
      return acc
  letUses (v : LetValue .pure) (acc : Std.HashSet FVarId) : TransM (Std.HashSet FVarId) := do
    match v with
    | .const n _ args =>
      let callee? ← peekDecl? n
      match callee? with
      | some callee =>
        if args.size != callee.params.size then return acc.insertMany (argVars args)
        let borrows ← match callee.value with
          | .code _ => borrowedParams n
          | _ => pure (callee.params.map fun p => isNatOrInt p.type)
        let mut acc := acc
        for (a, b) in args.zip borrows do
          if let .fvar x := a then
            unless b do acc := acc.insert x
        return acc
      -- A constructor, or an operation on numbers.
      | none => return acc.insertMany (argVars args)
    | .fvar f args => return (acc.insert f).insertMany (argVars args)
    | _ => return acc

end

end Vxlc.Translate
