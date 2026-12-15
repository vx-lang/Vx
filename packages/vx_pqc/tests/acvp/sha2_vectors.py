#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Turns the NIST ACVP test vectors of SHA-224, SHA-256, SHA-384, SHA-512, SHA-512/224 and
SHA-512/256 into the text records that tests/frontend/pass/packages/vx_pqc_sha2.vx reads.

Usage: sha2_vectors.py [--all] <folder>

<folder> holds SHA2-224-1.0, SHA2-256-1.0, SHA2-384-1.0, SHA2-512-1.0, SHA2-512-224-1.0 and
SHA2-512-256-1.0, each with the internalProjection.json of github.com/usnistgov/ACVP-Server,
gen-val/json-files. run_all_sha2.sh downloads them.

Without --all, the script keeps the vectors that sha2.txt holds. The padding is where SHA-2 goes
wrong: the length of the message must fit after it in the last block. So the script keeps:

- each message of at most 64 bits,
- each message of at most 4 blocks that ends within 16 bits of the start of the length field, or
  of the end of a block,
- the 4 shortest messages of more than 2 blocks,
- the shortest message whose 1 bit of padding falls in the first byte of the length field, so that
  the length needs one more block,
- each Monte Carlo test.

With --all, it keeps every vector, also the large data tests of 1 to 8 GiB.

Each record is one line. A number is decimal, and bytes are hex, or `-` for no bytes:

  H <algorithm> <test id> <message bits> <message> <hash>
  M <algorithm> <test id> <alternate> <seed>
  R <hash>                    (100 lines, the results of the M record before them)
  L <algorithm> <test id> <part> <message bits> <hash>

The algorithms are 1 to 6 for SHA-224, SHA-256, SHA-384, SHA-512, SHA-512/224 and SHA-512/256.
<alternate> is 1 for the alternate Monte Carlo test of ACVP, which keeps each message as long as
the seed, else 0. An L record repeats the bytes of <part> until the message has <message bits>
bits.
"""
import json
import os
import sys

# The folder of each algorithm, its number in the records, the bits of a block, and the bits of
# the length field at the end of the last block.
ALGORITHMS = [
    ("SHA2-224-1.0", 1, 512, 64),
    ("SHA2-256-1.0", 2, 512, 64),
    ("SHA2-384-1.0", 3, 1024, 128),
    ("SHA2-512-1.0", 4, 1024, 128),
    ("SHA2-512-224-1.0", 5, 1024, 128),
    ("SHA2-512-256-1.0", 6, 1024, 128),
]


def hex_or_dash(text):
    return text if text else "-"


def near_an_edge(bits, block, length_field):
    rest = bits % block
    return (abs(rest - (block - length_field)) <= 16 or rest >= block - 16
            or (bits >= block and rest < 16))


def main():
    args = sys.argv[1:]
    everything = "--all" in args
    args = [a for a in args if a != "--all"]
    if len(args) != 1:
        sys.exit(__doc__)
    out = sys.stdout
    out.write("# NIST ACVP vectors of SHA-2. %s\n" % ("All of them." if everything else
                                                     "The selection of sha2_vectors.py."))
    for folder, number, block, length_field in ALGORITHMS:
        data = json.load(open(os.path.join(args[0], folder, "internalProjection.json")))
        for group in data["testGroups"]:
            kind = group["testType"]
            longer = sorted(t["len"] for t in group["tests"] if t["len"] > 2 * block)[:4]
            start = block - length_field
            spill = sorted(t["len"] for t in group["tests"] if start <= t["len"] % block < start + 8)[:1]
            for test in group["tests"]:
                tc = test["tcId"]
                if kind == "AFT":
                    bits = test["len"]
                    if (everything or bits <= 64 or bits in longer or bits in spill
                            or (near_an_edge(bits, block, length_field) and bits <= 4 * block)):
                        out.write("H %d %d %d %s %s\n" % (number, tc, bits, hex_or_dash(test["msg"]),
                                                          test["md"]))
                elif kind == "MCT":
                    results = test["resultsArray"]
                    assert len(results) == 100, "a Monte Carlo test has 100 results"
                    assert test["len"] == len(test["msg"]) * 4
                    alternate = 1 if group["mctVersion"] == "alternate" else 0
                    out.write("M %d %d %d %s\n" % (number, tc, alternate, test["msg"]))
                    for r in results:
                        out.write("R %s\n" % r["md"])
                elif kind == "LDT":
                    big = test["largeMsg"]
                    assert big["expansionTechnique"] == "repeating"
                    assert big["contentLength"] % 8 == 0 and big["fullLength"] % big["contentLength"] == 0
                    if everything:
                        out.write("L %d %d %s %d %s\n" % (number, tc, big["content"],
                                                          big["fullLength"], test["md"]))
                else:
                    sys.exit("unknown test type %s in %s" % (kind, folder))


if __name__ == "__main__":
    main()
