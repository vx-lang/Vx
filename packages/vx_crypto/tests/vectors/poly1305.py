#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of Poly1305 as the text records that
tests/frontend/pass/packages/vx_crypto_poly1305.vx reads.

Usage:
  poly1305.py <go-crypto folder> > poly1305.txt
  poly1305.py --check-openssl

The folder is golang.org/x/crypto at commit 9fdfd382df7f. The script reads
internal/poly1305/vectors_test.go in it.

The records start with the vectors of RFC 8439: section 2.5.2 and all of Appendix A.3. The vectors
of the Go package follow. Each record is one line, and bytes are hex, lowest byte first:

  V <source> <number> <key> <message> <tag> <state>
  B <rounds> <tag>

A B record is the burn-in test of Go with fewer rounds. Go runs 10^10 rounds only with its -stress
flag, and its tag is 5e3b866aea0b636d240c83c428f84bfa. Each round sets the key and the message
from the tag of the round before. This script computes the 10000-round tag with its own Python
Poly1305, and `poly1305.py --check-openssl` checks both that burn-in tag and the X vector against
OpenSSL through Python `cryptography`.

The source is R for RFC 8439, G for Go and X for a vector that this project added. The number counts the vectors of a source from 1.
A message of 0 bytes is "-". The state is "-", or the start value of the accumulator h in hex
for the 4 vectors of Go that set it. A program that has no way to set h skips those.

The script computes each tag again with the plain Poly1305 below, which uses Python integers. A
mistake in a vector stops it. A vector with a state is checked with that start value.
"""
import re
import sys

P = 2**130 - 5

RFC_8439 = [
    # Section 2.5.2.
    ("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b",
     b"Cryptographic Forum Research Group".hex(),
     "a8061dc1305136c6c22b8baf0c0127a9"),
    # Appendix A.3, test vector 1: a zero key and a zero message.
    ("00" * 32, "00" * 64, "00" * 16),
    # Test vector 2: r is 0, so the tag is s.
    ("00" * 16 + "36e5f6b5c5e06070f0efca96227a863e",
     b"Any submission to the IETF intended by the Contributor for publication as all or part of an "
     b"IETF Internet-Draft or RFC and any statement made within the context of an IETF activity is "
     b"considered an \"IETF Contribution\". Such statements include oral statements in IETF "
     b"sessions, as well as written and electronic communications made at any time or place, which "
     b"are addressed to".hex(),
     "36e5f6b5c5e06070f0efca96227a863e"),
    # Test vector 3: s is 0.
    ("36e5f6b5c5e06070f0efca96227a863e" + "00" * 16,
     b"Any submission to the IETF intended by the Contributor for publication as all or part of an "
     b"IETF Internet-Draft or RFC and any statement made within the context of an IETF activity is "
     b"considered an \"IETF Contribution\". Such statements include oral statements in IETF "
     b"sessions, as well as written and electronic communications made at any time or place, which "
     b"are addressed to".hex(),
     "f3477e7cd95417af89a6b8794c310cf0"),
    # Test vector 4.
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0",
     b"'Twas brillig, and the slithy toves\nDid gyre and gimble in the wabe:\n"
     b"All mimsy were the borogoves,\nAnd the mome raths outgrabe.".hex(),
     "4541669a7eaaee61e708dc7cbcc5eb62"),
    # Test vector 5: the sum h + m is 2^130 - 1 after the first block.
    ("02" + "00" * 15 + "00" * 16, "ff" * 16, "03" + "00" * 15),
    # Test vector 6.
    ("02" + "00" * 15 + "ff" * 16, "02" + "00" * 15, "03" + "00" * 15),
    # Test vector 7.
    ("01" + "00" * 31, "ff" * 16 + "f0" + "ff" * 15 + "11" + "00" * 15, "05" + "00" * 15),
    # Test vector 8.
    ("01" + "00" * 31, "ff" * 16 + "fb" + "fe" * 15 + "01" * 16, "00" * 16),
    # Test vector 9.
    ("02" + "00" * 31, "fd" + "ff" * 15, "fa" + "ff" * 15),
    # Test vector 10: the sum has 131 bits before the reduction.
    ("01" + "00" * 7 + "04" + "00" * 23,
     "e33594d7505e43b9" + "00" * 8 + "3394d7505e4379cd01" + "00" * 7 + "00" * 16 + "01" + "00" * 15,
     "14" + "00" * 7 + "55" + "00" * 7),
    # Test vector 11: the final reduction of a 131-bit sum.
    ("01" + "00" * 7 + "04" + "00" * 23,
     "e33594d7505e43b9" + "00" * 8 + "3394d7505e4379cd01" + "00" * 7 + "00" * 16,
     "13" + "00" * 15),
]

HEADER = """# Test vectors for Poly1305. packages/vx_crypto/tests/vectors/poly1305.py made this file.
# Source 1, records R: RFC 8439, section 2.5.2 and Appendix A.3 (vectors 1 to 11).
# Source 2, records G: golang.org/x/crypto at commit 9fdfd382df7f, internal/poly1305/vectors_test.go.
#   Copyright 2018 The Go Authors (BSD-3-Clause). Four of its vectors set the start value of h.
# Source 3, records X: vectors that this project added. The Python code in poly1305.py computes
#   the tag, and `poly1305.py --check-openssl` checks it against OpenSSL.
# Format: V <source> <number> <key> <message> <tag> <state>. Bytes are hex. "-" is an empty message
# or no state. The record "B <rounds> <tag>" is the burn-in test of Go with 10000 rounds. The
# Python code in poly1305.py computes its tag, and `poly1305.py --check-openssl` checks it against
# OpenSSL."""


def poly1305(key, msg, h=0):
    """Poly1305 of section 2.5.1 of RFC 8439, with Python integers."""
    r = int.from_bytes(key[:16], "little") & 0x0ffffffc0ffffffc0ffffffc0fffffff
    s = int.from_bytes(key[16:], "little")
    for i in range(0, len(msg), 16):
        block = msg[i:i + 16]
        n = int.from_bytes(block + b"\x01", "little")
        h = (h + n) * r % P
    return ((h % P + s) % 2**128).to_bytes(16, "little")


def record(source, number, key, msg, tag, state=None):
    assert len(key) == 64 and len(tag) == 32, (source, number)
    h = 0
    if state is not None:
        # The Go test writes the state as 3 words of 64 bits, most significant word first.
        h = int(state, 16)
    got = poly1305(bytes.fromhex(key), bytes.fromhex(msg), h)
    assert got.hex() == tag, (source, number, got.hex())
    return "V %s %d %s %s %s %s" % (source, number, key, msg or "-", tag, state or "-")


# Vectors that this project added. Each makes a limb of h reach 2^26 in the code of poly1305.vx,
# so the carry of that limb matters. The tag (06000000000000000000000000000000) comes from the
# Python Poly1305 above, and `poly1305.py --check-openssl` checks it against OpenSSL.
EXTRA = [
    ("04" + "00" * 31, "ff" * 16),
]

# Reduced round count for Go's TestBurnin loop. The tag (5c79f178bdbed31fee694ffae49915c5) comes
# from the Python Poly1305 above, and `poly1305.py --check-openssl` checks it against OpenSSL.
BURN_IN_ROUNDS = 10000


def burn_in(rounds):
    """The loop of TestBurnin in Go: a key of 1s, a message of 25 bytes of 2, and `rounds` rounds."""
    key = bytes([1] * 32)
    msg = bytes([2] * 25)
    for _ in range(rounds):
        out = poly1305(key, msg)
        key = out + out
        msg = out + out[:9]
    return out.hex()


def check_openssl():
    """Check the EXTRA vectors and the burn-in tag against OpenSSL through Python `cryptography`."""
    from cryptography.hazmat.backends.openssl import backend
    from cryptography.hazmat.primitives.poly1305 import Poly1305

    failed = 0
    for number, (key_hex, msg_hex) in enumerate(EXTRA, 1):
        key = bytes.fromhex(key_hex)
        msg = bytes.fromhex(msg_hex)
        want = poly1305(key, msg).hex()
        got = Poly1305.generate_tag(key, msg).hex()
        ok = got == want
        failed += 0 if ok else 1
        print(f"X {number} ({got}): {'same as' if ok else 'NOT the same as'} {backend.openssl_version_text()}")

    key = bytes([1] * 32)
    msg = bytes([2] * 25)
    for _ in range(BURN_IN_ROUNDS):
        out = Poly1305.generate_tag(key, msg)
        key = out + out
        msg = out + out[:9]
    got_burn = out.hex()
    want_burn = burn_in(BURN_IN_ROUNDS)
    ok_burn = got_burn == want_burn
    failed += 0 if ok_burn else 1
    print(
        f"B {BURN_IN_ROUNDS} ({got_burn}): "
        f"{'same as' if ok_burn else 'NOT the same as'} {backend.openssl_version_text()}"
    )
    return 1 if failed else 0


def go_vectors(text):
    text = re.sub(r"//[^\n]*", "", text)
    text = text[text.index("var testData"):]
    out = []
    for chunk in re.split(r"\n\t\{", text)[1:]:
        fields = {}
        for name, value in re.findall(r'(key|tag|in|state):\s*((?:"[0-9a-f]*"\s*\+?\s*)+)', chunk):
            fields[name] = "".join(re.findall(r'"([0-9a-f]*)"', value))
        out.append(fields)
    return out


def main():
    if sys.argv[1:] == ["--check-openssl"]:
        return check_openssl()
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    text = open(sys.argv[1] + "/internal/poly1305/vectors_test.go").read()
    print(HEADER)
    for number, (key, msg, tag) in enumerate(RFC_8439, 1):
        print(record("R", number, key, msg, tag))
    vectors = go_vectors(text)
    assert len(vectors) == 72, len(vectors)
    for number, v in enumerate(vectors, 1):
        print(record("G", number, v["key"], v.get("in", ""), v["tag"], v.get("state")))
    for number, (key, msg) in enumerate(EXTRA, 1):
        print(record("X", number, key, msg, poly1305(bytes.fromhex(key), bytes.fromhex(msg)).hex()))
    print("B %d %s" % (BURN_IN_ROUNDS, burn_in(BURN_IN_ROUNDS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
