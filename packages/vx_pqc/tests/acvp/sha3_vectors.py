#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Turns the NIST ACVP test vectors of SHA3-224, SHA3-256, SHA3-384, SHA3-512, SHAKE128 and
SHAKE256 into the text records that tests/frontend/pass/packages/vx_pqc_sha3.vx reads.

Usage: sha3_vectors.py [--all] <folder>

<folder> holds SHA3-224-2.0, SHA3-256-2.0, SHA3-384-2.0, SHA3-512-2.0, SHAKE-128-1.0 and
SHAKE-256-1.0, each with the internalProjection.json of github.com/usnistgov/ACVP-Server,
gen-val/json-files. run_all.sh downloads them.

Without --all, the script keeps the vectors that sha3.txt holds. The padding and the block
ends are where a sponge goes wrong, so it keeps:

- each message of at most 64 bits,
- each message of at most 8 blocks that ends within 16 bits of the end of a block,
- the 4 shortest messages of more than 2 blocks,
- each output of SHAKE of at most 256 bits, or within 16 bits of the end of a block, or of
  4096 bits,
- each Monte Carlo test.

With --all, it keeps every vector, also the large data tests of 1 to 8 GiB.

Each record is one line. A number is decimal, and bytes are hex, or `-` for no bytes:

  H <algorithm> <test id> <message bits> <message> <output bits> <output>
  M <algorithm> <test id> <seed> <least output bits> <most output bits>
  R <output bits> <output>          (100 lines, the results of the M record before them)
  L <algorithm> <test id> <part> <message bits> <output>

The algorithms are 1 for SHA3-256, 2 for SHA3-512, 3 for SHAKE128, 4 for SHAKE256, 5 for SHA3-224
and 6 for SHA3-384. An L record repeats the bytes of <part> until the message has <message bits>
bits.
"""
import json
import os
import sys

# The folder of each algorithm, its number in the records, and its rate in bits.
ALGORITHMS = [
    ("SHA3-256-2.0", 1, 1088),
    ("SHA3-512-2.0", 2, 576),
    ("SHAKE-128-1.0", 3, 1344),
    ("SHAKE-256-1.0", 4, 1088),
    ("SHA3-224-2.0", 5, 1152),
    ("SHA3-384-2.0", 6, 832),
]


def hex_or_dash(text):
    return text if text else "-"


def near_a_block_end(bits, rate):
    return bits % rate >= rate - 16 or (bits >= rate and bits % rate < 16)


def main():
    args = sys.argv[1:]
    everything = "--all" in args
    args = [a for a in args if a != "--all"]
    if len(args) != 1:
        sys.exit(__doc__)
    out = sys.stdout
    out.write("# NIST ACVP vectors of SHA-3 and SHAKE. %s\n" % ("All of them." if everything else
                                                                "The selection of sha3_vectors.py."))
    for folder, number, rate in ALGORITHMS:
        data = json.load(open(os.path.join(args[0], folder, "internalProjection.json")))
        for group in data["testGroups"]:
            kind = group["testType"]
            longer = sorted(t["len"] for t in group["tests"] if t["len"] > 2 * rate)[:4]
            for test in group["tests"]:
                tc = test["tcId"]
                if kind == "AFT":
                    out_bits = test.get("outLen", len(test["md"]) * 4)
                    bits = test["len"]
                    if (everything or bits <= 64 or bits in longer
                            or (near_a_block_end(bits, rate) and bits <= 8 * rate)):
                        out.write("H %d %d %d %s %d %s\n" % (number, tc, test["len"],
                                                             hex_or_dash(test["msg"]), out_bits,
                                                             test["md"]))
                elif kind == "VOT":
                    bits = test["outLen"]
                    if everything or bits <= 256 or near_a_block_end(bits, rate) or bits == 4096:
                        out.write("H %d %d %d %s %d %s\n" % (number, tc, test["len"],
                                                             hex_or_dash(test["msg"]),
                                                             test["outLen"], test["md"]))
                elif kind == "MCT":
                    results = test["resultsArray"]
                    assert len(results) == 100, "a Monte Carlo test has 100 results"
                    least = group.get("minOutLen", 0)
                    most = group.get("maxOutLen", 0)
                    out.write("M %d %d %s %d %d\n" % (number, tc, test["msg"], least, most))
                    for r in results:
                        out.write("R %d %s\n" % (r.get("outLen", len(r["md"]) * 4), r["md"]))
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
