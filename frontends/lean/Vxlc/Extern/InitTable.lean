--===- InitTable.lean - Vx Lean frontend -----------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
/-
The functions that Lean writes in C (`@[extern "lean_..."]`), and the `lean_core` function that
vxlc calls for each one. vxlc finds a row by the C name, so `Nat.decEq` and `Nat.beq` share the
row of `lean_nat_dec_eq`. A C name without a row stops vxlc with an error.

The fixed-width operations that become a Vx operator or a `prim.vx` call are in
`Translate/Ops.lean`, not here.
-/
import Vxlc.IR.VxAST

namespace Vxlc.Extern
open Vxlc.IR

/-- How a value goes into a `lean_core` function, or comes out of it. -/
inductive Kind where
  /-- A `Nat`. It goes in as `&Nat`. -/
  | nat
  /-- An `Int`. It goes in as `&Int`. -/
  | int
  /-- A number of this Vx type. Lean holds an `Int8` as a `UInt8`, so vxlc casts the value. -/
  | num (t : IntTy)
  | bool
  deriving BEq

/-- One row of the table. -/
structure Row where
  /-- Lean's C name, such as `lean_nat_add`. -/
  cName : String
  /-- The `lean_core` module that has the function, such as `nat`. -/
  module : String
  /-- The `lean_core` function. Most rows use the C name. -/
  vxName : String
  params : List Kind
  result : Kind

private def row (module cName : String) (params : List Kind) (result : Kind)
    (vxName : String := cName) : Row :=
  { cName, module, vxName, params, result }

def rows : List Row := [
  -- `lean_core/nat.vx`
  row "nat" "lean_nat_add" [.nat, .nat] .nat,
  row "nat" "lean_nat_sub" [.nat, .nat] .nat,
  row "nat" "lean_nat_mul" [.nat, .nat] .nat,
  row "nat" "lean_nat_div" [.nat, .nat] .nat,
  row "nat" "lean_nat_div_exact" [.nat, .nat] .nat,
  row "nat" "lean_nat_mod" [.nat, .nat] .nat,
  row "nat" "lean_nat_pred" [.nat] .nat,
  row "nat" "lean_nat_dec_eq" [.nat, .nat] .bool,
  row "nat" "lean_nat_dec_lt" [.nat, .nat] .bool,
  row "nat" "lean_nat_dec_le" [.nat, .nat] .bool,
  row "nat" "lean_nat_land" [.nat, .nat] .nat,
  row "nat" "lean_nat_lor" [.nat, .nat] .nat,
  row "nat" "lean_nat_lxor" [.nat, .nat] .nat,
  row "nat" "lean_nat_shiftl" [.nat, .nat] .nat,
  row "nat" "lean_nat_shiftr" [.nat, .nat] .nat,
  row "nat" "lean_nat_pow" [.nat, .nat] .nat,
  row "nat" "lean_nat_powmod" [.nat, .nat, .nat] .nat,
  row "nat" "lean_nat_gcd" [.nat, .nat] .nat,
  row "nat" "lean_nat_log2" [.nat] .nat,
  row "nat" "lean_uint8_to_nat" [.num .u64] .nat (vxName := "lean_uint64_to_nat"),
  row "nat" "lean_uint16_to_nat" [.num .u64] .nat (vxName := "lean_uint64_to_nat"),
  row "nat" "lean_uint32_to_nat" [.num .u64] .nat (vxName := "lean_uint64_to_nat"),
  row "nat" "lean_uint64_to_nat" [.num .u64] .nat,
  row "nat" "lean_usize_to_nat" [.num .u64] .nat,
  row "nat" "lean_uint8_of_nat" [.nat] (.num .u8),
  row "nat" "lean_uint16_of_nat" [.nat] (.num .u16),
  row "nat" "lean_uint32_of_nat" [.nat] (.num .u32),
  row "nat" "lean_uint64_of_nat" [.nat] (.num .u64),
  row "nat" "lean_usize_of_nat" [.nat] (.num .u64),
  row "nat" "lean_int8_of_nat" [.nat] (.num .i8),
  row "nat" "lean_int16_of_nat" [.nat] (.num .i16),
  row "nat" "lean_int32_of_nat" [.nat] (.num .i32),
  row "nat" "lean_int64_of_nat" [.nat] (.num .i64),
  row "nat" "lean_isize_of_nat" [.nat] (.num .i64),
  -- `lean_core/int.vx`
  row "int" "lean_nat_to_int" [.nat] .int,
  row "int" "lean_int_neg_succ_of_nat" [.nat] .int,
  row "int" "lean_nat_abs" [.int] .nat,
  row "int" "lean_int_neg" [.int] .int,
  row "int" "lean_int_add" [.int, .int] .int,
  row "int" "lean_int_sub" [.int, .int] .int,
  row "int" "lean_int_mul" [.int, .int] .int,
  row "int" "lean_int_div" [.int, .int] .int,
  row "int" "lean_int_div_exact" [.int, .int] .int,
  row "int" "lean_int_mod" [.int, .int] .int,
  row "int" "lean_int_ediv" [.int, .int] .int,
  row "int" "lean_int_emod" [.int, .int] .int,
  row "int" "lean_int_dec_eq" [.int, .int] .bool,
  row "int" "lean_int_dec_lt" [.int, .int] .bool,
  row "int" "lean_int_dec_le" [.int, .int] .bool,
  row "int" "lean_int_dec_nonneg" [.int] .bool,
  row "int" "lean_int8_to_int" [.num .i8] .int,
  row "int" "lean_int16_to_int" [.num .i16] .int,
  row "int" "lean_int32_to_int" [.num .i32] .int,
  row "int" "lean_int64_to_int_sint" [.num .i64] .int,
  row "int" "lean_isize_to_int" [.num .i64] .int (vxName := "lean_int64_to_int_sint"),
  row "int" "lean_int8_of_int" [.int] (.num .i8),
  row "int" "lean_int16_of_int" [.int] (.num .i16),
  row "int" "lean_int32_of_int" [.int] (.num .i32),
  row "int" "lean_int64_of_int" [.int] (.num .i64),
  row "int" "lean_isize_of_int" [.int] (.num .i64)]

/-- The row of the C function `cName`. -/
def find? (cName : String) : Option Row :=
  rows.find? (·.cName == cName)

end Vxlc.Extern
