#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of Poly1305 as the text records that
tests/frontend/pass/packages/vx_crypto_poly1305.vx reads.

Usage: python3 -I poly1305.py > poly1305.txt

The script needs the Python package `cryptography`, which computes Poly1305 with OpenSSL.

The records start with the vectors of RFC 8439: section 2.5.2 and all of Appendix A.3. The vectors
of this project follow. Each record is one line, and bytes are hex, lowest byte first:

  V <source> <number> <key> <message> <tag>
  C <rounds> <key> <tag>

The source is R for RFC 8439 and X for a vector of this project. The number counts the vectors of
a source from 1. A message of 0 bytes is "-". SHAKE-256 of a label gives the key and the message of
most vectors of this project. The others have keys and messages with many bits set.

A C record is a chain of tags. Round i tags the first i % 64 bytes of the key twice over. The tag
and the first 16 bytes of the key are the key of the next round. The record gives the first key and
the tag of the last round.

The script computes each tag with the plain Poly1305 below, which uses Python integers, and with
OpenSSL. It stops when they differ, or when a vector of the RFC gives another tag.
"""
import hashlib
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
# Source 2, records X: vectors of this project. Python and OpenSSL computed each tag.
# Format: V <source> <number> <key> <message> <tag>. Bytes are hex. "-" is an empty message.
# The record "C <rounds> <key> <tag>" is a chain of tags. poly1305.py describes it."""


def poly1305(key, msg, h=0):
    """Poly1305 of section 2.5.1 of RFC 8439, with Python integers."""
    r = int.from_bytes(key[:16], "little") & 0x0ffffffc0ffffffc0ffffffc0fffffff
    s = int.from_bytes(key[16:], "little")
    for i in range(0, len(msg), 16):
        block = msg[i:i + 16]
        n = int.from_bytes(block + b"\x01", "little")
        h = (h + n) * r % P
    return ((h % P + s) % 2**128).to_bytes(16, "little")


def openssl_tag(key, msg):
    from cryptography.hazmat.primitives.poly1305 import Poly1305

    return Poly1305.generate_tag(key, msg)


def tag_both(key, msg):
    """The tag of OpenSSL, after a check that the Python Poly1305 gives the same."""
    got = openssl_tag(key, msg)
    if got != poly1305(key, msg):
        sys.exit(f"OpenSSL and the Python Poly1305 differ for key {key.hex()}")
    return got


def record(source, number, key, msg, tag):
    assert len(key) == 64 and len(tag) == 32, (source, number)
    assert tag_both(bytes.fromhex(key), bytes.fromhex(msg)).hex() == tag, (source, number)
    return "V %s %d %s %s %s" % (source, number, key, msg or "-", tag)


def shake(label, n):
    return hashlib.shake_256(("vx_crypto poly1305 " + label).encode()).digest(n)


def made_vectors():
    """The key and the message of each vector of this project."""
    out = [
        # A limb of h reaches 2^26 in the code of poly1305.vx, so the carry of that limb matters.
        (bytes.fromhex("04" + "00" * 31), bytes.fromhex("ff" * 16)),
    ]
    # Each bit that the clamp keeps is set in r, and s is 2^128 - 1. The bytes of the message are
    # all 0xff, so each limb of h is large, and h + s passes 2^128.
    for n in (1, 15, 16, 17, 32, 64, 160, 256):
        out.append((b"\xff" * 32, b"\xff" * n))
    # s is 2^128 - 1, and r and the message come from SHAKE-256.
    for n in (16, 33, 100):
        out.append((shake(f"top s {n} r", 16) + b"\xff" * 16, shake(f"top s {n} message", n)))
    # Each length from 0 to 33 bytes, and lengths near multiples of 16 up to 1024 bytes.
    for n in list(range(34)) + [47, 48, 49, 63, 64, 65, 79, 80, 81, 127, 128, 129, 255, 256, 257, 1000, 1024]:
        out.append((shake(f"length {n} key", 32), shake(f"length {n} message", n)))
    return out


CHAIN_ROUNDS = 10000


def chain(rounds, key, tag_of):
    """The chain of tags of the C record. `tag_of` computes one tag."""
    for i in range(rounds):
        tag = tag_of(key, (key + key)[: i % 64])
        key = tag + key[:16]
    return tag


def main():
    if len(sys.argv) != 1:
        sys.exit(__doc__)
    print(HEADER)
    for number, (key, msg, tag) in enumerate(RFC_8439, 1):
        print(record("R", number, key, msg, tag))
    for number, (key, msg) in enumerate(made_vectors(), 1):
        print(record("X", number, key.hex(), msg.hex(), tag_both(key, msg).hex()))
    key = shake("chain key", 32)
    tag = chain(CHAIN_ROUNDS, key, openssl_tag)
    assert tag == chain(CHAIN_ROUNDS, key, poly1305), "OpenSSL and the Python Poly1305 differ in the chain"
    print("C %d %s %s" % (CHAIN_ROUNDS, key.hex(), tag.hex()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
