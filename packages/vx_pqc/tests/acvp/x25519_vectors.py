#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of X25519 as the text records that
tests/frontend/pass/packages/vx_pqc_x25519.vx reads.

Usage: x25519_vectors.py <x25519_test.json> > x25519.txt

x25519_test.json is testvectors_v1/x25519_test.json of Wycheproof, at commit 531e301a6b5d:
https://raw.githubusercontent.com/C2SP/wycheproof/531e301a6b5dddf7313a106bca1dd1dc04aed310/testvectors_v1/x25519_test.json
The script checks the SHA-256 hash of the file.

The records start with the 6 vectors of RFC 7748: the 2 of section 5.2, and the 4 calls of the
Diffie-Hellman example of section 6.1. The 518 vectors of Wycheproof follow. Each record is one
line, and bytes are hex, lowest byte first:

  V <source> <number> <scalar> <u-coordinate> <result>

The source is R for RFC 7748 and W for Wycheproof. The number counts the vectors of RFC 7748 from
1, and it is the tcId of a vector of Wycheproof. The script computes each result again with the
plain X25519 below, so a mistake in a vector stops it.
"""
import hashlib
import json
import sys

JSON_SHA256 = "35c3f5231cf25cc640b524d403461deee9e49441d5d915a3a25b2c8ff5adbe7d"

ALICE = "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"
ALICE_PUBLIC = "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
BOB = "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb"
BOB_PUBLIC = "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
SHARED = "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
BASE = "09" + "00" * 31

RFC_7748 = [
    ("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4",
     "e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c",
     "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"),
    ("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d",
     "e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493",
     "95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957"),
    (ALICE, BASE, ALICE_PUBLIC),
    (BOB, BASE, BOB_PUBLIC),
    (ALICE, BOB_PUBLIC, SHARED),
    (BOB, ALICE_PUBLIC, SHARED),
]

P = 2**255 - 19


def x25519(scalar, u):
    """X25519 as section 5 of RFC 7748 writes it, with the integers of Python."""
    k = bytearray(scalar)
    k[0] &= 248
    k[31] = (k[31] & 127) | 64
    k = int.from_bytes(k, "little")
    x1 = int.from_bytes(u, "little") & (2**255 - 1)
    x2, z2, x3, z3, swap = 1, 0, x1, 1, 0
    for t in range(254, -1, -1):
        bit = (k >> t) & 1
        if swap ^ bit:
            x2, x3, z2, z3 = x3, x2, z3, z2
        swap = bit
        a, b = (x2 + z2) % P, (x2 - z2) % P
        aa, bb = a * a % P, b * b % P
        e = (aa - bb) % P
        da, cb = (x3 - z3) * a % P, (x3 + z3) * b % P
        x3, z3 = (da + cb) ** 2 % P, x1 * (da - cb) ** 2 % P
        x2, z2 = aa * bb % P, e * (aa + 121665 * e) % P
    if swap:
        x2, z2 = x3, z3
    return (x2 * pow(z2, P - 2, P) % P).to_bytes(32, "little")


def record(source, number, scalar, u, result):
    assert all(len(h) == 64 for h in (scalar, u, result))
    assert x25519(bytes.fromhex(scalar), bytes.fromhex(u)).hex() == result, (source, number)
    return "V %s %d %s %s %s" % (source, number, scalar, u, result)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    data = open(sys.argv[1], "rb").read()
    if hashlib.sha256(data).hexdigest() != JSON_SHA256:
        sys.exit("x25519_vectors.py: the SHA-256 hash of %s is not the one of commit 531e301a6b5d"
                 % sys.argv[1])
    for number, vector in enumerate(RFC_7748, 1):
        print(record("R", number, *vector))
    for group in json.loads(data)["testGroups"]:
        for test in group["tests"]:
            print(record("W", test["tcId"], test["private"], test["public"], test["shared"]))


if __name__ == "__main__":
    main()
