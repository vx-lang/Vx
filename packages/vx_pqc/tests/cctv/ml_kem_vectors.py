#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Turns the C2SP CCTV test vectors of ML-KEM (https://c2sp.org/CCTV/ML-KEM) into the text
records that tests/frontend/pass/packages/vx_pqc_ml_kem_cctv.vx reads.

Usage: ml_kem_vectors.py <folder>

<folder> holds the folders strcmp, modulus and unluckysample of CCTV's ML-KEM folder.
update_ml_kem.sh downloads them and writes ml_kem.txt.

Each record is one line. A number is decimal, and bytes are hex:

  S <set> <dk> <c> <K>
  U <set> <d> <z> <m> <SHA3-256 of ek> <SHA3-256 of dk> <SHA3-256 of c> <K>
  B <set> <ek>
  M <set> <offset> <bytes>

The sets are 1 to 3 for ML-KEM-512, ML-KEM-768 and ML-KEM-1024.

S is a strcmp vector: a ciphertext that differs from the one that decapsulation makes again,
after a zero byte. Decapsulation must give K.

U is an unlucky vector: its matrix needs more than 575 bytes of SHAKE128 for one polynomial.
The key pair comes from d and z, and the encapsulation with m gives c and K.

B and M are the bad encapsulation keys of CCTV's modulus folder. Each one has one coefficient
from q to 4095. They differ from one key in one or two bytes, so B gives that key, and each M
gives the bytes of one bad key at <offset>. The base key itself has every coefficient below q.
"""
import gzip
import hashlib
import os
import sys

SETS = ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]
Q = 3329


def sha3_256_hex(data):
    return hashlib.sha3_256(data).hexdigest().upper()


def read_fields(path):
    """The `name = hex` lines of a CCTV file, as a list of records, one at each blank line."""
    records = [{}]
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                if records[-1]:
                    records.append({})
                continue
            name, value = line.split(" = ")
            records[-1][name] = bytes.fromhex(value)
    return [r for r in records if r]


def coefficients(ek, k):
    """The 12-bit coefficients of the k polynomials of an encapsulation key."""
    out = []
    for i in range(0, 384 * k, 3):
        b0, b1, b2 = ek[i], ek[i + 1], ek[i + 2]
        out.append(b0 | ((b1 & 15) << 8))
        out.append((b1 >> 4) | (b2 << 4))
    return out


def bad_keys(path, s, k):
    """The B and M records of one modulus file."""
    with gzip.open(path, "rt") as f:
        keys = [bytes.fromhex(line.strip()) for line in f if line.strip()]
    n = len(keys[0])
    assert n == 384 * k + 32 and all(len(key) == n for key in keys)
    # Each byte of the base key is the value most keys have there.
    base = bytearray(n)
    for at in range(n):
        values = [key[at] for key in keys]
        base[at] = max(set(values), key=values.count)
    base = bytes(base)
    assert max(coefficients(base, k)) < Q
    lines = [f"B {s} {base.hex().upper()}"]
    for key in keys:
        assert max(coefficients(key, k)) >= Q
        changed = [at for at in range(n) if key[at] != base[at]]
        first, last = changed[0], changed[-1]
        assert last - first <= 1
        assert base[:first] + key[first:last + 1] + base[last + 1:] == key
        lines.append(f"M {s} {first} {key[first:last + 1].hex().upper()}")
    return lines


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    lines = ["# C2SP CCTV vectors of ML-KEM. ml_kem_vectors.py describes the records."]
    for s, name in enumerate(SETS, start=1):
        for r in read_fields(os.path.join(folder, "strcmp", name + ".txt")):
            lines.append(f"S {s} {r['dk'].hex().upper()} {r['c'].hex().upper()} "
                         f"{r['K'].hex().upper()}")
    for s, name in enumerate(SETS, start=1):
        for r in read_fields(os.path.join(folder, "unluckysample", name + ".txt")):
            lines.append(f"U {s} {r['d'].hex().upper()} {r['z'].hex().upper()} "
                         f"{r['m'].hex().upper()} {sha3_256_hex(r['ek'])} {sha3_256_hex(r['dk'])} "
                         f"{sha3_256_hex(r['c'])} {r['K'].hex().upper()}")
    for s, name in enumerate(SETS, start=1):
        lines += bad_keys(os.path.join(folder, "modulus", name + ".txt.gz"), s, s + 1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
