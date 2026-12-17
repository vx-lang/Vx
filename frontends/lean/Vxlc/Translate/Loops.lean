--===- Loops.lean - Vx Lean frontend ----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
Finds the loops in a Lean function, before `Code.lean` translates it.

Lean's compiled code has no loops. A loop is a tail call: `let r := f args; return r`. Vx does
not guarantee tail calls, so vxlc turns each tail call into a jump back to the start of a Vx
`loop`. Without this, a long loop uses one stack frame for each step and overflows the stack.

- A tail-call group is a set of functions that reach each other through tail calls, such as
  `isEven` and `isOdd`. Most groups hold one function. vxlc merges a group of two or more into
  one function with a loop.
- A join point that leads to a tail call of the group becomes a state of the loop. Every other
  join point becomes a helper function. A helper function cannot continue the loop of its caller.

A Lean join point never jumps to itself or to a later join point. So a cycle between join points
always goes through a tail call. Lean copies a join point that one place jumps to into that place
(`shouldInlineLocal`), so vxlc does not see one.
-/
import Vxlc.Translate.Basic

namespace Vxlc.Translate
open Lean Lean.Compiler.LCNF

/-- The function and the arguments, when `let d; k` is a call that `k` returns at once. -/
def tailCall? (d : LetDecl .pure) (k : Code .pure) : Option (Name × Array (Arg .pure)) :=
  match d.value, k with
  | .const n _ args, .return x => if x == d.fvarId then some (n, args) else none
  | _, _ => none

/-- The tail calls in `c`, each with its arguments. -/
partial def tailCalls (c : Code .pure) : Array (Name × Array (Arg .pure)) :=
  match c with
  | .let d k => match tailCall? d k with
    | some call => #[call]
    | none => tailCalls k
  | .fun d k _ | .jp d k => tailCalls d.value ++ tailCalls k
  | .cases cs => cs.alts.foldl (fun acc alt => acc ++ tailCalls alt.getCode) #[]
  | .jmp .. | .return _ | .unreach _ => #[]

/-- For each parameter of `fn`, true when a tail call of `fn` to itself gives it a new value.
Each other parameter keeps its value in the loop, so it needs no `let mut` variable. -/
def changedParams (fn : Name) (params : Array (Param .pure)) (body : Code .pure) : Array Bool :=
  let calls := (tailCalls body).filter (·.1 == fn)
  params.mapIdx fun i p => calls.any fun (_, args) =>
    match args[i]? with
    | some (.fvar x) => x != p.fvarId
    | _ => true

/-- The loops of one function. -/
structure LoopInfo where
  /-- The join points that become states of the loop: they lead to a tail call of the group. -/
  states : Std.HashSet FVarId := {}
  /-- True when the body leads to a tail call of the group. -/
  loops : Bool := false

/-- True when `c` leads to a tail call of `group`, directly or through join points. `jpLoops`
holds the answer for each join point that `c` can jump to. -/
private partial def leadsToTailCall (group : Array Name) :
    Code .pure → StateM (Std.HashMap FVarId Bool) Bool
  | .let d k => do
    if let some (n, _) := tailCall? d k then
      if group.contains n then return true
    leadsToTailCall group k
  | .jp d k => do
    let l ← leadsToTailCall group d.value
    modify (·.insert d.fvarId l)
    leadsToTailCall group k
  | .fun _ k _ => leadsToTailCall group k
  | .jmp j _ => return (← get).getD j false
  | .cases cs =>
    -- Visit every branch, so that each join point inside gets its answer.
    cs.alts.foldlM (fun acc alt => return (← leadsToTailCall group alt.getCode) || acc) false
  | .return _ | .unreach _ => pure false

/-- The loops of the function body `c`, in the tail-call group `group`. -/
def loopInfo (group : Array Name) (c : Code .pure) : LoopInfo :=
  let (loops, jpLoops) := (leadsToTailCall group c).run {}
  let states := jpLoops.fold (init := {}) fun acc j l => if l then acc.insert j else acc
  { states, loops }

/-- The functions with compiled code that `fn` calls in tail position with all their arguments.
`main` is never one: it runs once. vxlc keeps the answer, because each function that it
translates looks at the tail calls of the functions it reaches. -/
private def tailCallees (fn : Name) : TransM (Array Name) := do
  if let some known := (← get).tailCallees.find? fn then return known
  let mut out := #[]
  if let some decl ← getMonoDecl? fn then
    if let .code body := decl.value then
      for (n, args) in tailCalls body do
        if n == `main || out.contains n then continue
        let some callee ← getMonoDecl? n | continue
        if let .code _ := callee.value then
          if callee.params.size == args.size then out := out.push n
  modify fun s => { s with tailCallees := s.tailCallees.insert fn out }
  return out

/-- The functions that `start` reaches through the edges `next`, with `start` itself. -/
private def reachable (start : Name) (next : Name → TransM (Array Name)) :
    TransM (Std.HashSet Name) := do
  let mut seen : Std.HashSet Name := ({} : Std.HashSet Name).insert start
  let mut todo := #[start]
  repeat
    let some g := todo.back? | break
    todo := todo.pop
    for n in ← next g do
      unless seen.contains n do
        seen := seen.insert n
        todo := todo.push n
  return seen

/-- The tail-call group of `fn`: the functions that `fn` reaches through tail calls and that reach
`fn` back. They are sorted by their Vx names, so that the output is the same each time. -/
def tailCallGroup (fn : Name) : TransM (Array Name) := do
  let reached ← reachable fn tailCallees
  -- A function that reaches `fn` back is in `reached`, and so is each function on its way to `fn`.
  -- So the search back from `fn` needs only the tail calls of the functions in `reached`.
  let mut callers : Std.HashMap Name (Array Name) := {}
  for g in reached do
    for n in ← tailCallees g do
      callers := callers.insert n ((callers.getD n #[]).push g)
  let group ← reachable fn fun g => pure (callers.getD g #[])
  return group.toArray.qsort (fun a b => a.mangle < b.mangle)

end Vxlc.Translate
