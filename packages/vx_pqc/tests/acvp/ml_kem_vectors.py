#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Turns the NIST ACVP test vectors of ML-KEM into the text records that
tests/frontend/pass/packages/vx_pqc_ml_kem.vx reads.

Usage: ml_kem_vectors.py [--all] <folder>

<folder> holds ML-KEM-keyGen-FIPS203 and ML-KEM-encapDecap-FIPS203, each with the
internalProjection.json of github.com/usnistgov/ACVP-Server, gen-val/json-files.
run_all_ml_kem.sh downloads them.

Without --all, the script keeps the vectors that ml_kem.txt holds. A key takes the most space, so
it keeps:

- every key pair, as the SHA3-256 hashes of its two keys,
- the first 2 encapsulations of each parameter set,
- for each parameter set, the first decapsulation and key check for each reason.

With --all, it keeps every vector.

Each record is one line. A number is decimal, and bytes are hex:

  K <set> <test id> <d> <z> <SHA3-256 of ek> <SHA3-256 of dk>
  E <set> <test id> <ek> <m> <SHA3-256 of c> <K>
  D <set> <test id> <dk> <c> <K>
  C <set> <test id> <ek> <passed>
  H <set> <test id> <dk> <passed>

The sets are 1 to 3 for ML-KEM-512, ML-KEM-768 and ML-KEM-1024. E is an encapsulation with the
message m, and D a decapsulation. C is the check of an encapsulation key, and H the check of a
decapsulation key. <passed> is 1 for a key that passes its check, else 0.
"""
import hashlib
import json
import os
import sys

SETS = ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]
ENCAPSULATIONS_KEPT = 2


def sha3_256_hex(text):
    return hashlib.sha3_256(bytes.fromhex(text)).hexdigest().upper()


def load(folder, name):
    with open(os.path.join(folder, name, "internalProjection.json")) as f:
        return json.load(f)


def main():
    args = sys.argv[1:]
    keep_all = "--all" in args
    args = [a for a in args if a != "--all"]
    if len(args) != 1:
        sys.exit(__doc__)
    folder = args[0]
    lines = ["# NIST ACVP vectors of ML-KEM. The selection of ml_kem_vectors.py."]
    if keep_all:
        lines[0] = "# NIST ACVP vectors of ML-KEM. Every vector."

    for group in load(folder, "ML-KEM-keyGen-FIPS203")["testGroups"]:
        s = SETS.index(group["parameterSet"]) + 1
        for t in group["tests"]:
            lines.append(f"K {s} {t['tcId']} {t['d']} {t['z']} {sha3_256_hex(t['ek'])} "
                         f"{sha3_256_hex(t['dk'])}")

    for group in load(folder, "ML-KEM-encapDecap-FIPS203")["testGroups"]:
        s = SETS.index(group["parameterSet"]) + 1
        function = group["function"]
        reasons_seen = set()
        for i, t in enumerate(group["tests"]):
            if function == "encapsulation":
                if keep_all or i < ENCAPSULATIONS_KEPT:
                    lines.append(f"E {s} {t['tcId']} {t['ek']} {t['m']} {sha3_256_hex(t['c'])} "
                                 f"{t['k']}")
                continue
            if not keep_all and t["reason"] in reasons_seen:
                continue
            reasons_seen.add(t["reason"])
            # NIST's files give a JSON Boolean.
            passed = 1 if t["testPassed"] is True else 0
            if function == "decapsulation":
                lines.append(f"D {s} {t['tcId']} {t['dk']} {t['c']} {t['k']}")
            elif function == "encapsulationKeyCheck":
                lines.append(f"C {s} {t['tcId']} {t['ek']} {passed}")
            elif function == "decapsulationKeyCheck":
                lines.append(f"H {s} {t['tcId']} {t['dk']} {passed}")
            else:
                sys.exit(f"unknown function {function}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
