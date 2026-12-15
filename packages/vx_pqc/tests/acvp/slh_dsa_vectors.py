#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Turns the NIST ACVP test vectors of SLH-DSA with SHAKE into the text records that
tests/frontend/pass/packages/vx_pqc_slh_dsa.vx reads.

Usage: slh_dsa_vectors.py [--all] <folder>

<folder> holds SLH-DSA-keyGen-FIPS205, SLH-DSA-sigGen-FIPS205 and SLH-DSA-sigVer-FIPS205, each
with the internalProjection.json of github.com/usnistgov/ACVP-Server, gen-val/json-files.
run_all_slh_dsa.sh downloads them.

The script keeps the six parameter sets with SHAKE, and the internal and the pure interfaces. It
leaves out the vectors of the pre-hash interface (HashSLH-DSA), because vx_pqc has no SHA-2 yet.

Without --all, the script keeps the vectors that slh_dsa.txt holds. A signature of an "s" set
takes the most time to make, and a signature to check takes the most space, so it keeps:

- the first 2 key pairs of each parameter set,
- for each parameter set and each group of signing tests, the test with the shortest message,
- the signing test of SHAKE-128f with the longest message,
- for SHAKE-128s, the signature check with the shortest message for each reason.

With --all, it keeps every vector.

Each record is one line. A number is decimal, and bytes are hex, or `-` for no bytes:

  K <set> <test id> <SK.seed> <SK.prf> <PK.seed> <secret key> <public key>
  S <set> <test id> <interface> <message> <context> <addrnd> <secret key> <signature hash>
  V <set> <test id> <interface> <message> <context> <public key> <signature> <valid>

The sets are 1 to 6 for SHAKE-128s, 128f, 192s, 192f, 256s and 256f. The interface is 0 for the
internal functions, and 1 for pure SLH-DSA, which signs a context string too. <addrnd> is `-` for
the deterministic variant. A signature has up to 49856 bytes, so an S record keeps only the first
32 bytes of the SHAKE256 hash of the signature. <valid> is 1 for a valid signature, else 0.
"""
import hashlib
import json
import os
import sys

SETS = ["128s", "128f", "192s", "192f", "256s", "256f"]
KEY_PAIRS_KEPT = 2


def hex_or_dash(text):
    return text if text else "-"


def set_number(group):
    name = group["parameterSet"]
    prefix = "SLH-DSA-SHAKE-"
    if not name.startswith(prefix) or name[len(prefix):] not in SETS:
        return 0
    return SETS.index(name[len(prefix):]) + 1


def groups(folder, name):
    path = os.path.join(folder, name, "internalProjection.json")
    for group in json.load(open(path))["testGroups"]:
        number = set_number(group)
        if number and group.get("preHash", "none") != "preHash":
            yield number, group


def interface(group):
    return 0 if group["signatureInterface"] == "internal" else 1


def message_bytes(test):
    return len(test["message"]) // 2


def main():
    args = sys.argv[1:]
    everything = "--all" in args
    args = [a for a in args if a != "--all"]
    if len(args) != 1:
        sys.exit(__doc__)
    folder = args[0]
    out = sys.stdout
    out.write("# NIST ACVP vectors of SLH-DSA with SHAKE. %s\n" %
              ("All of them." if everything else "The selection of slh_dsa_vectors.py."))

    for number, group in groups(folder, "SLH-DSA-keyGen-FIPS205"):
        tests = group["tests"] if everything else group["tests"][:KEY_PAIRS_KEPT]
        for t in tests:
            out.write("K %d %d %s %s %s %s %s\n" % (number, t["tcId"], t["skSeed"], t["skPrf"],
                                                    t["pkSeed"], t["sk"], t["pk"]))

    for number, group in groups(folder, "SLH-DSA-sigGen-FIPS205"):
        tests = group["tests"]
        if not everything:
            kept = [min(tests, key=message_bytes)]
            if SETS[number - 1] == "128f" and interface(group) == 0 and group["deterministic"]:
                kept.append(max(tests, key=message_bytes))
            tests = kept
        for t in tests:
            addrnd = "-" if group["deterministic"] else t["additionalRandomness"]
            digest = hashlib.shake_256(bytes.fromhex(t["signature"])).hexdigest(32)
            out.write("S %d %d %d %s %s %s %s %s\n" % (number, t["tcId"], interface(group),
                                                       hex_or_dash(t["message"]),
                                                       hex_or_dash(t.get("context", "")), addrnd,
                                                       t["sk"], digest))

    shortest = {}
    for number, group in groups(folder, "SLH-DSA-sigVer-FIPS205"):
        for t in group["tests"]:
            if everything:
                write_check(out, number, group, t)
            elif SETS[number - 1] == "128s":
                best = shortest.get(t["reason"])
                if best is None or message_bytes(t) < message_bytes(best[2]):
                    shortest[t["reason"]] = (number, group, t)
    for number, group, t in sorted(shortest.values(), key=lambda kept: kept[2]["tcId"]):
        write_check(out, number, group, t)


def write_check(out, number, group, t):
    out.write("V %d %d %d %s %s %s %s %d\n" % (number, t["tcId"], interface(group),
                                               hex_or_dash(t["message"]),
                                               hex_or_dash(t.get("context", "")), t["pk"],
                                               t["signature"], 1 if t["testPassed"] else 0))


if __name__ == "__main__":
    main()
