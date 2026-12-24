#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Turns the test vectors of round 3 of Falcon into the text records that
tests/frontend/pass/packages/vx_pqc_fn_dsa_check.vx reads.

Usage: fn_dsa_vectors.py [--all] <falcon-round3.zip>

falcon-round3.zip is the package of round 3 from https://falcon-sign.info/. run_all_fn_dsa.sh
downloads it. The script checks the SHA-256 hash of the file, and reads KAT/falcon512-KAT.rsp
and KAT/falcon1024-KAT.rsp from it. Each file has 100 vectors, numbered 0 to 99. Vector k signs a
message of 33 * (k + 1) bytes.

Without --all, the script keeps the vectors that fn_dsa.txt holds: vectors 0 to 4 and vector 99,
the one with the longest message, of each parameter set. With --all, it keeps every vector.

Each record is one line. A number is decimal, and bytes are hex:

  V <set> <vector> <public key> <signed message>

The set is 1 for FN-DSA-512 and 2 for FN-DSA-1024. The signed message is the `sm` of the file:
the length of the signature in 2 bytes, the 40 bytes of the nonce, the message, and the
signature. The script checks that the message in it is the `msg` of the file.
"""
import hashlib
import sys
import zipfile

ZIP_SHA256 = "d625407dbda9e5835f610aaeba1147e029988a6610e0107dfd292033138e1d47"
FILES = [(1, 9, "falcon-round3/KAT/falcon512-KAT.rsp"), (2, 10, "falcon-round3/KAT/falcon1024-KAT.rsp")]
KEPT = {0, 1, 2, 3, 4, 99}
NONCE_BYTES = 40


def vectors(text):
    vector = {}
    for line in text.splitlines():
        if " = " not in line:
            continue
        key, value = line.split(" = ", 1)
        if key == "count" and vector:
            yield vector
            vector = {}
        vector[key] = value
    if vector:
        yield vector


def record(number, logn, vector):
    pk = bytes.fromhex(vector["pk"])
    sm = bytes.fromhex(vector["sm"])
    msg = bytes.fromhex(vector["msg"])
    sig_bytes = sm[0] * 256 + sm[1]
    assert pk[0] == logn
    assert len(sm) == int(vector["smlen"]) == 2 + NONCE_BYTES + len(msg) + sig_bytes
    assert sm[2 + NONCE_BYTES:2 + NONCE_BYTES + len(msg)] == msg
    assert sm[2 + NONCE_BYTES + len(msg)] == 0x20 + logn
    return "V %d %s %s %s" % (number, vector["count"], vector["pk"], vector["sm"])


def main():
    args = sys.argv[1:]
    keep_all = "--all" in args
    args = [a for a in args if a != "--all"]
    if len(args) != 1:
        sys.exit(__doc__)
    data = open(args[0], "rb").read()
    if hashlib.sha256(data).hexdigest() != ZIP_SHA256:
        sys.exit("fn_dsa_vectors.py: the SHA-256 hash of %s is not the one of round 3" % args[0])
    archive = zipfile.ZipFile(args[0])
    print("# Test vectors of round 3 of Falcon. The selection of fn_dsa_vectors.py.")
    for number, logn, name in FILES:
        for vector in vectors(archive.read(name).decode()):
            if keep_all or int(vector["count"]) in KEPT:
                print(record(number, logn, vector))


if __name__ == "__main__":
    main()
