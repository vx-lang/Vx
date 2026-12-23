--===- nat_large_values_match_lean.lean - Vx Lean frontend ------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
-- Lean's answers for `Nat` values of thousands of digits: 1000!, 2^4000, and an RSA key of 1128
-- bits, made from the primes 2^521 - 1 and 2^607 - 1. nat_large_values_match_lean.vx prints the
-- same lines with lean_core/nat.vx, and the runner compares the two outputs.

@[noinline] def factorial (n : Nat) : Nat := Id.run do
  let mut acc := 1
  for i in [1:n+1] do
    acc := acc * i
  return acc

@[noinline] def checkFactorial (n : Nat) : IO Unit := do
  let f := factorial n
  IO.println s!"{n}! = {f}"
  IO.println s!"{n}! / {n - 2}! = {f / factorial (n - 2)}"
  IO.println s!"{n}! % (2^127 - 1) = {f % (2 ^ 127 - 1)}"
  IO.println s!"gcd({n}!, 2^4000) = {Nat.gcd f (2 ^ 4000)}"
  IO.println s!"log2({n}!) = {Nat.log2 f}"

@[noinline] def checkPowers (e : Nat) : IO Unit := do
  IO.println s!"2^{e} = {2 ^ e}"
  IO.println s!"1 <<< {e} = {1 <<< e}"
  IO.println s!"(2^{e} - 1) >>> 3000 = {(2 ^ e - 1) >>> 3000}"

@[noinline] def checkRsa (m e d n : Nat) : IO Unit := do
  let c := Nat.powMod m e n
  IO.println s!"encrypted = {c}"
  IO.println s!"decrypted = {Nat.powMod c d n}"

def main : IO Unit := do
  checkFactorial 1000
  checkPowers 4000
  checkRsa 123456789012345678901234567890 65537
    605309440029444797632079365922351903778944636504290628815687804447518401725202045830587428993072200378798732205389608178468869002370652053408838463061590768976059755211666722868590174546762165023955171158423681809701058604934000382033836393559131564093520170601086332978178762009136501271874027235396379522707933355224417396404416034089473
    3646154850295011369707131011438711095400799139943170490872585628683549034362552065955809589514611470241298944167703929337528884908857116141935206466329731087514964112054543019336536216107629523597606330154669196064144182472739556974502462402438903115845725630946428943768540714098264727068026730424033578827886916761701429264950573899186177
