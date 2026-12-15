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

The script keeps the six parameter sets with SHAKE, and all three interfaces: the internal
functions, pure SLH-DSA and HashSLH-DSA.

Without --all, the script keeps the vectors that slh_dsa.txt holds. A signature of an "s" set
takes the most time to make, and a signature to check takes the most space, so it keeps:

- the first 2 key pairs of each parameter set,
- for each parameter set and each group of signing tests, the test with the shortest message,
- the signing test of SHAKE-128f with the longest message,
- for each hash function of HashSLH-DSA, the signing test of an "f" set with the shortest message,
- for SHAKE-128s, the signature check of the internal functions or of pure SLH-DSA with the
  shortest message for each reason,
- for SHAKE-128s, the valid signature of HashSLH-DSA with the shortest message, and the one with a
  changed message.

With --all, it keeps every vector.

Each record is one line. A number is decimal, and bytes are hex, or `-` for no bytes:

  K <set> <test id> <SK.seed> <SK.prf> <PK.seed> <secret key> <public key>
  S <set> <test id> <interface> <hash> <message> <context> <addrnd> <secret key> <signature hash>
  V <set> <test id> <interface> <hash> <message> <context> <public key> <signature> <valid>

The sets are 1 to 6 for SHAKE-128s, 128f, 192s, 192f, 256s and 256f. The interface is 0 for the
internal functions, 1 for pure SLH-DSA and 2 for HashSLH-DSA. Pure SLH-DSA and HashSLH-DSA sign a
context string too. <hash> is the hash function of HashSLH-DSA, as the last number of its OID: 1
for SHA-256, 2 for SHA-384 and so on, as in section 10.2.2 of FIPS 205. It is 0 for the other
interfaces. <addrnd> is `-` for
the deterministic variant. A signature has up to 49856 bytes, so an S record keeps only the first
32 bytes of the SHAKE256 hash of the signature. <valid> is 1 for a valid signature, else 0.
"""
import hashlib
import json
import os
import sys

SETS = ["128s", "128f", "192s", "192f", "256s", "256f"]
# The hash functions of HashSLH-DSA, in the order of the last numbers of their OIDs.
HASHES = ["SHA2-256", "SHA2-384", "SHA2-512", "SHA2-224", "SHA2-512/224", "SHA2-512/256",
          "SHA3-224", "SHA3-256", "SHA3-384", "SHA3-512", "SHAKE-128", "SHAKE-256"]
KEY_PAIRS_KEPT = 2
VALID = "valid signature and message - signature should verify successfully"
CHANGED_MESSAGE = "modified message"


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
        if number:
            yield number, group


def interface(group):
    if group["signatureInterface"] == "internal":
        return 0
    return 2 if group["preHash"] == "preHash" else 1


def hash_number(test):
    name = test.get("hashAlg", "none")
    return 0 if name == "none" else HASHES.index(name) + 1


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

    signing = list(groups(folder, "SLH-DSA-sigGen-FIPS205"))
    shortest_hash = {}
    for number, group in signing:
        for t in group["tests"]:
            best = shortest_hash.get(t["hashAlg"])
            if interface(group) == 2 and SETS[number - 1].endswith("f") and (
                    best is None or message_bytes(t) < message_bytes(best)):
                shortest_hash[t["hashAlg"]] = t
    for number, group in signing:
        tests = group["tests"]
        if not everything:
            kept = [min(tests, key=message_bytes)]
            if SETS[number - 1] == "128f" and interface(group) == 0 and group["deterministic"]:
                kept.append(max(tests, key=message_bytes))
            kept += [t for t in tests if t in shortest_hash.values() and t not in kept]
            tests = kept
        for t in tests:
            addrnd = "-" if group["deterministic"] else t["additionalRandomness"]
            digest = hashlib.shake_256(bytes.fromhex(t["signature"])).hexdigest(32)
            out.write("S %d %d %d %d %s %s %s %s %s\n" % (number, t["tcId"], interface(group),
                                                          hash_number(t), hex_or_dash(t["message"]),
                                                       hex_or_dash(t.get("context", "")), addrnd,
                                                       t["sk"], digest))

    shortest = {}
    for number, group in groups(folder, "SLH-DSA-sigVer-FIPS205"):
        for t in group["tests"]:
            if everything:
                write_check(out, number, group, t)
            elif SETS[number - 1] == "128s":
                hashed = interface(group) == 2
                if hashed and t["reason"] not in (VALID, CHANGED_MESSAGE):
                    continue
                key = (hashed, t["reason"])
                best = shortest.get(key)
                if best is None or message_bytes(t) < message_bytes(best[2]):
                    shortest[key] = (number, group, t)
    for number, group, t in sorted(shortest.values(), key=lambda kept: kept[2]["tcId"]):
        write_check(out, number, group, t)


def write_check(out, number, group, t):
    out.write("V %d %d %d %d %s %s %s %s %d\n" % (number, t["tcId"], interface(group),
                                                  hash_number(t), hex_or_dash(t["message"]),
                                               hex_or_dash(t.get("context", "")), t["pk"],
                                               t["signature"], 1 if t["testPassed"] else 0))


if __name__ == "__main__":
    main()
