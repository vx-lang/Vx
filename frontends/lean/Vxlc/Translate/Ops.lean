--===- Ops.lean - Vx Lean frontend -----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The Lean operations on numbers and `Bool` that become a Vx operator, a cast or a function of
`lean_core::prim`.

An operation whose Vx operator gives another answer than Lean calls a function of `prim.vx`
instead. Division and remainder by zero, shifts by the width or more, and conversions from a
float out of range are such cases. Vx `+`, `-` and `*` wrap on the fixed-width types, as Lean's do.

vxlc knows a `Nat` literal while it translates. Where an operation turns it into another type,
such as `UInt8.ofNat 300`, the result is a literal too. The other operations on `Nat` and `Int` are
functions that Lean writes in C, and `Extern/InitTable.lean` has them.
-/
import Vxlc.Translate.Basic

namespace Vxlc.Translate
open Lean
open Vxlc.IR hiding Expr Ident Param

/-- A value that the translated code holds, or knows while vxlc translates. -/
inductive Val where
  /-- A Vx value. `known` is its value when vxlc knows it. -/
  | rt (e : VxExpr) (ty : Ty) (known : Option Bool := none)
  /-- No data at run time: a proof, a type, `Unit` or the IO world. -/
  | erased
  /-- A `Nat` that vxlc knows while it translates. `var` is the Vx variable that holds a value
  above `2^64 - 1`, so that the program builds it once. -/
  | nat (n : Nat) (var : Option VxIdent := none)
  deriving Inhabited

/-- A family of fixed-width integer types, such as `UInt8`. -/
structure IntFamily where
  /-- The Lean type, such as `Int8`. -/
  lean : Name
  /-- The Vx type that holds the value. `Int8` is `UInt8` in Lean's compiled code, so it is `u8`. -/
  carrier : IntTy
  /-- The Vx type that reads the value with its sign, for the signed types. -/
  signed : Option IntTy
  /-- The part of the C names in `lean.h`, such as `uint8` in `lean_uint8_div`. -/
  stem : String
  bits : Nat

def intFamilies : List IntFamily := [
  ⟨``UInt8, .u8, none, "uint8", 8⟩, ⟨``UInt16, .u16, none, "uint16", 16⟩,
  ⟨``UInt32, .u32, none, "uint32", 32⟩, ⟨``UInt64, .u64, none, "uint64", 64⟩,
  ⟨``USize, .u64, none, "uint64", 64⟩,
  ⟨``Int8, .u8, some .i8, "int8", 8⟩, ⟨``Int16, .u16, some .i16, "int16", 16⟩,
  ⟨``Int32, .u32, some .i32, "int32", 32⟩, ⟨``Int64, .u64, some .i64, "int64", 64⟩,
  ⟨``ISize, .u64, some .i64, "int64", 64⟩]

/-- A float type: the Lean type, the Vx type, and the part of the C names in `lean.h`. -/
structure FloatFamily where
  lean : Name
  vx : FloatTy
  stem : String

def floatFamilies : List FloatFamily :=
  [⟨``Float, .f64, "float"⟩, ⟨``Float32, .f32, "float32"⟩]

private def intLit (fn : Name) (t : IntTy) (v : Int) : TransM VxExpr :=
  match IntLit.of? t v with
  | some l => pure (.lit (.int l))
  | none => throwError s!"vxlc: {v} does not fit in a {t.name} in {fn}. This is a bug in vxlc."

private def prim (name : String) (args : List VxExpr) : TransM VxExpr := do
  useRuntime "prim"
  return .call (← ident name) args

/-- The Vx value of a run-time argument. -/
private def expr (fn op : Name) : Val → TransM VxExpr
  | .rt e _ _ => pure e
  | .erased => throwError s!"vxlc: {op} in {fn} got an erased value. This is a bug in vxlc."
  | .nat .. => throwError s!"vxlc: {op} in {fn} got a Nat literal. This is a bug in vxlc."

private def bool (e : VxExpr) (known : Option Bool := none) : Val := .rt e .bool known

/-- An operation on a fixed-width integer type. -/
private def intOp (fn op : Name) (f : IntFamily) (method : String) (args : Array Val) :
    TransM (Option Val) := do
  let carrier := Ty.int f.carrier
  let rt (e : VxExpr) : Option Val := some (.rt e carrier)
  -- The value with its sign, for an operation that depends on it.
  let view (e : VxExpr) : VxExpr := match f.signed with
    | some s => .cast e (.int s)
    | none => e
  let arg (i : Nat) : TransM VxExpr := expr fn op (args[i]?.getD .erased)
  let binary (o : BinOp) : TransM (Option Val) := do return rt (.binary o (← arg 0) (← arg 1))
  let compare (o : BinOp) : TransM (Option Val) := do
    return some (bool (.binary o (view (← arg 0)) (view (← arg 1))))
  -- A function of prim.vx. A signed one takes and gives the signed type.
  let helper (suffix : String) : TransM (Option Val) := do
    let call ← prim s!"lean_{f.stem}_{suffix}" [view (← arg 0), view (← arg 1)]
    return rt (if f.signed.isSome then .cast call carrier else call)
  match method with
  | "add" => binary .add
  | "sub" => binary .sub
  | "mul" => binary .mul
  | "land" => binary .bitAnd
  | "lor" => binary .bitOr
  | "xor" => binary .bitXor
  | "neg" => return rt (.binary .sub (← intLit fn f.carrier 0) (← arg 0))
  | "complement" =>
    return rt (.binary .bitXor (← arg 0) (← intLit fn f.carrier (2 ^ f.bits - 1)))
  | "div" => helper "div"
  | "mod" => helper "mod"
  | "shiftLeft" => helper "shift_left"
  | "shiftRight" => helper "shift_right"
  | "decEq" => compare .eq
  | "decLt" => compare .lt
  | "decLe" => compare .le
  | "ofNat" =>
    match args[0]? with
    | some (Val.nat n _) => return rt (← intLit fn f.carrier (n % 2 ^ f.bits))
    | _ => return none
  | "toFloat" => return some (.rt (.cast (view (← arg 0)) (.float .f64)) (.float .f64))
  | "toFloat32" => return some (.rt (.cast (view (← arg 0)) (.float .f32)) (.float .f32))
  | _ =>
    -- A conversion to another integer type, such as `UInt8.toUInt32` or `Int8.toInt64`.
    let target := intFamilies.find? fun g => method == "to" ++ g.lean.toString
    match target with
    | some g => return some (.rt (.cast (view (← arg 0)) (.int g.carrier)) (.int g.carrier))
    | none => return none

/-- An operation on a float type. -/
private def floatOp (fn op : Name) (f : FloatFamily) (method : String) (args : Array Val) :
    TransM (Option Val) := do
  let ty := Ty.float f.vx
  let rt (e : VxExpr) : Option Val := some (.rt e ty)
  let arg (i : Nat) : TransM VxExpr := expr fn op (args[i]?.getD .erased)
  let binary (o : BinOp) : TransM (Option Val) := do return rt (.binary o (← arg 0) (← arg 1))
  let compare (o : BinOp) : TransM (Option Val) := do
    return some (bool (.binary o (← arg 0) (← arg 1)))
  let lit (x : Float) : VxExpr := match f.vx with
    | .f64 => .lit (.f64 x.toBits)
    | .f32 => .lit (.f32 x.toFloat32.toBits)
  match method with
  | "add" => binary .add
  | "sub" => binary .sub
  | "mul" => binary .mul
  | "div" => binary .div
  | "neg" => return rt (.unary .neg (← arg 0))
  | "decLt" => compare .lt
  | "decLe" => compare .le
  | "beq" => compare .eq
  | "sqrt" => return rt (.methodCall (← arg 0) (← ident "sqrt") [])
  | "toBits" =>
    let bits : IntTy := match f.vx with | .f64 => .u64 | .f32 => .u32
    return some (.rt (.methodCall (← arg 0) (← ident "to_bits") []) (.int bits))
  | "toFloat" => return some (.rt (.cast (← arg 0) (.float .f64)) (.float .f64))
  | "toFloat32" => return some (.rt (.cast (← arg 0) (.float .f32)) (.float .f32))
  | "ofScientific" =>
    -- Lean computes the value. Then the bits are the same as in Lean's program.
    match args[0]?, args[1]?, args[2]? with
    | some (Val.nat m _), some (Val.rt _ _ (some s)), some (Val.nat e _) =>
      match f.vx with
      | .f64 => return rt (lit (Float.ofScientific m s e))
      | .f32 => return rt (.lit (.f32 (Float32.ofScientific m s e).toBits))
    | _, _, _ => fail fn s!"{op} takes values known only at run time. vxlc cannot translate it yet."
  | "ofNat" =>
    match args[0]? with
    | some (Val.nat n _) =>
      match f.vx with
      | .f64 => return rt (lit (Float.ofNat n))
      | .f32 => return rt (.lit (.f32 (Float32.ofNat n).toBits))
    | _ => return none
  | _ =>
    let target := intFamilies.find? fun g => g.signed.isNone && method == "to" ++ g.lean.toString
    match target with
    | some g =>
      let call ← prim s!"lean_{f.stem}_to_{g.stem}" [← arg 0]
      return some (.rt call (.int g.carrier))
    | none => return none

/-- An operation on `Bool`. -/
private def boolOp (fn op : Name) (args : Array Val) : TransM (Option Val) := do
  let arg (i : Nat) : TransM VxExpr := expr fn op (args[i]?.getD .erased)
  let binary (o : BinOp) : TransM (Option Val) := do
    return some (bool (.binary o (← arg 0) (← arg 1)))
  match op with
  | ``Bool.true => return some (bool (.lit (.bool true)) (some true))
  | ``Bool.false => return some (bool (.lit (.bool false)) (some false))
  | ``not => return some (bool (.unary .not (← arg 0)))
  | ``and | ``strictAnd => binary .and
  | ``or | ``strictOr => binary .or
  | ``xor => binary .ne
  | ``Bool.decEq | ``instDecidableEqBool => binary .eq
  | _ => return none

/-- The value of the operation `op` on `args`, or `none` when `op` is not in the table. -/
def lowerOp (fn op : Name) (args : Array Val) : TransM (Option Val) := do
  if let some v ← boolOp fn op args then return some v
  let .str pre method := op | return none
  if let some f := intFamilies.find? (·.lean == pre) then
    return ← intOp fn op f method args
  if let some f := floatFamilies.find? (·.lean == pre) then
    return ← floatOp fn op f method args
  return none

end Vxlc.Translate
