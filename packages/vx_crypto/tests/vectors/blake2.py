#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors for BLAKE2b, BLAKE2s, BLAKE2Xb, and BLAKE2Xs as the text records
that tests/frontend/pass/packages/vx_crypto_blake2.vx and
tests/frontend/pass/packages/vx_crypto_blake2s_past_4_gib.vx read.

Usage:
  blake2.py <blake2-ref folder> <go-crypto folder> > blake2.txt
  blake2.py --limits > blake2_limits.txt

- The blake2-ref folder is BLAKE2/BLAKE2 at commit ed1974ea83433eba7b2d95c5dcd9ac33cb847913
  (CC0-1.0 / OpenSSL / Apache-2.0). The script reads blake2b-kat.txt, blake2s-kat.txt, and
  blake2-kat.json (blake2b, blake2s, blake2xb, and blake2xs entries).
- The go-crypto folder is golang.org/x/crypto at commit 9fdfd382df7f (BSD-3-Clause, Copyright
  The Go Authors). The script reads blake2b/blake2b_test.go (hashes, hashes2X, unknown-length
  expected digest) and blake2s/blake2s_test.go (hashes, hashes128, hashes2X, unknown-length
  expected digest).

Each record in blake2.txt is one line. Bytes are lowercase hex, and "-" is no bytes:

  V <source> <number> <algo> <size> <key> <msg> <expected>

Sources in blake2.txt:
  R  RFC 7693 Appendices A and B ("abc" for BLAKE2b-512 and BLAKE2s-256).
  B  BLAKE2/BLAKE2 blake2b-kat.txt (keyed) and blake2-kat.json (unkeyed blake2b). The 256
     keyed vectors are checked to match both blake2-kat.json and Go's blake2b/hashes.
  S  BLAKE2/BLAKE2 blake2s-kat.txt (keyed) and blake2-kat.json (unkeyed blake2s). The 256
     keyed vectors are checked to match both blake2-kat.json and Go's blake2s/hashes.
  M  Go's blake2s/hashes128 (256 keyed BLAKE2s-128 vectors).
  X  BLAKE2/BLAKE2 blake2-kat.json blake2xb (unkeyed and keyed). The 256 keyed vectors are
     checked to match Go's blake2b/hashes2X.
  Y  BLAKE2/BLAKE2 blake2-kat.json blake2xs (unkeyed and keyed). The 256 keyed vectors are
     checked to match Go's blake2s/hashes2X.
  U  Go's TestHashes2X unknown-length vectors (BLAKE2Xb and BLAKE2Xs, 64 bytes read).
  P  Seeded random cases from Python's hashlib.blake2b and hashlib.blake2s: every digest size
     (1..64 for BLAKE2b, 1..32 for BLAKE2s), key lengths 0, 1, and max, and message lengths
     around block boundaries (0, 1, block - 1, block, block + 1, 2 * block).
  L  Long BLAKE2Xb and BLAKE2Xs outputs past 256 pieces, produced by the pure Python port of
     RFC 7693 Appendices C and D in this script after checking it against hashlib for every
     BLAKE2b and BLAKE2s KAT vector and against blake2-kat.json for every BLAKE2Xb and
     BLAKE2Xs entry (and Go's unknown-length XOF vectors). No outside vector exists for them.

Algorithms:
  b   BLAKE2b (size = digest length, 1..64)
  s   BLAKE2s (size = digest length, 1..32)
  m   BLAKE2s-128 MAC (size = 16)
  xb  BLAKE2Xb (size = known output length >= 1, or 0 for BLAKE2X_UNKNOWN_LENGTH)
  xs  BLAKE2Xs (size = known output length >= 1, or 0 for BLAKE2X_UNKNOWN_LENGTH)

Each record in blake2_limits.txt is one line:

  C <number> <size> <key> <pieces> <tail> <expected>

where the message is <pieces> copies of the 1 MiB piece whose byte k is (k * 131 + 7) & 255,
followed by the first <tail> bytes of the same piece. Python's hashlib.blake2s computes the
expected digests.
"""

import hashlib
import json
import os
import platform
import random
import re
import struct
import sys

HEADER = """# Test vectors for BLAKE2b, BLAKE2s, BLAKE2Xb, and BLAKE2Xs.
# packages/vx_crypto/tests/vectors/blake2.py made this file.
# Licenses: BLAKE2/BLAKE2 at ed1974ea8343 is CC0-1.0, OpenSSL or Apache-2.0, at your choice.
#   golang.org/x/crypto at 9fdfd382df7f: Copyright 2016 The Go Authors (BSD-3-Clause).
# Source R: RFC 7693 Appendices A and B ("abc" for BLAKE2b-512 and BLAKE2s-256).
# Source B: BLAKE2/BLAKE2 blake2b-kat.txt (256 keyed) and blake2-kat.json (256 unkeyed);
#   keyed entries match golang.org/x/crypto blake2b/blake2b_test.go hashes.
# Source S: BLAKE2/BLAKE2 blake2s-kat.txt (256 keyed) and blake2-kat.json (256 unkeyed);
#   keyed entries match golang.org/x/crypto blake2s/blake2s_test.go hashes.
# Source M: golang.org/x/crypto blake2s/blake2s_test.go hashes128 (256 keyed BLAKE2s-128).
# Source X: BLAKE2/BLAKE2 blake2-kat.json blake2xb (256 unkeyed + 256 keyed);
#   keyed entries match golang.org/x/crypto blake2b/blake2b_test.go hashes2X.
# Source Y: BLAKE2/BLAKE2 blake2-kat.json blake2xs (256 unkeyed + 256 keyed);
#   keyed entries match golang.org/x/crypto blake2s/blake2s_test.go hashes2X.
# Source U: golang.org/x/crypto TestHashes2X unknown-length vectors (BLAKE2Xb and BLAKE2Xs).
# Source P: seeded random cases from Python hashlib.blake2b and hashlib.blake2s (every digest
#   size, key lengths 0, 1 and max, and message lengths around block boundaries).
# Source L: long BLAKE2Xb and BLAKE2Xs outputs past 256 pieces, computed by the pure Python
#   port of RFC 7693 Appendices C and D in blake2.py after checking it against hashlib on every
#   BLAKE2b and BLAKE2s KAT vector and against blake2-kat.json on every BLAKE2Xb and BLAKE2Xs
#   entry. No outside test vector exists for these long outputs.
# Format: V <source> <number> <algo> <size> <key> <msg> <expected>. Bytes are hex, "-" is empty."""

# RFC 7693 Appendix A and Appendix B reference digests of "abc".
RFC7693_BLAKE2B_ABC = (
    "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1"
    "7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923"
)
RFC7693_BLAKE2S_ABC = (
    "508c5e8c327c14e2e1a72ba34eeb452f37458b209ed63a294d999b4c86675982"
)

# Pure Python port of RFC 7693 Appendices C (BLAKE2b) and D (BLAKE2s) with full parameter blocks,
# plus the BLAKE2X tree construction (blake2x.pdf).
MASK64 = 0xFFFFFFFFFFFFFFFF
MASK32 = 0xFFFFFFFF

IV_B = (
    0x6A09E667F3BCC908,
    0xBB67AE8584CAA73B,
    0x3C6EF372FE94F82B,
    0xA54FF53A5F1D36F1,
    0x510E527FADE682D1,
    0x9B05688C2B3E6C1F,
    0x1F83D9ABFB41BD6B,
    0x5BE0CD19137E2179,
)

IV_S = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)

SIGMA = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    (14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3),
    (11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4),
    (7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8),
    (9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13),
    (2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9),
    (12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11),
    (13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10),
    (6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5),
    (10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0),
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    (14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3),
)


def rotr64(x, n):
    return ((x >> n) | (x << (64 - n))) & MASK64


def rotr32(x, n):
    return ((x >> n) | (x << (32 - n))) & MASK32


def py_blake2b_compress(h, block, t, last):
    v = list(h) + list(IV_B)
    v[12] ^= t & MASK64
    v[13] ^= (t >> 64) & MASK64
    if last:
        v[14] ^= MASK64
    m = struct.unpack("<16Q", block)
    for r in range(12):
        s = SIGMA[r]
        for a, b, c, d, x, y in (
            (0, 4, 8, 12, m[s[0]], m[s[1]]),
            (1, 5, 9, 13, m[s[2]], m[s[3]]),
            (2, 6, 10, 14, m[s[4]], m[s[5]]),
            (3, 7, 11, 15, m[s[6]], m[s[7]]),
            (0, 5, 10, 15, m[s[8]], m[s[9]]),
            (1, 6, 11, 12, m[s[10]], m[s[11]]),
            (2, 7, 8, 13, m[s[12]], m[s[13]]),
            (3, 4, 9, 14, m[s[14]], m[s[15]]),
        ):
            v[a] = (v[a] + v[b] + x) & MASK64
            v[d] = rotr64(v[d] ^ v[a], 32)
            v[c] = (v[c] + v[d]) & MASK64
            v[b] = rotr64(v[b] ^ v[c], 24)
            v[a] = (v[a] + v[b] + y) & MASK64
            v[d] = rotr64(v[d] ^ v[a], 16)
            v[c] = (v[c] + v[d]) & MASK64
            v[b] = rotr64(v[b] ^ v[c], 63)
    return [h[i] ^ v[i] ^ v[i + 8] for i in range(8)]


def py_blake2b_param(data, param_block, outlen, key=b""):
    assert len(param_block) == 64
    p = struct.unpack("<8Q", param_block)
    h = [IV_B[i] ^ p[i] for i in range(8)]
    stream = (key.ljust(128, b"\x00") + data) if key else data
    n = len(stream)
    pos = 0
    while n - pos > 128:
        h = py_blake2b_compress(h, stream[pos:pos + 128], pos + 128, False)
        pos += 128
    last_block = stream[pos:].ljust(128, b"\x00")
    h = py_blake2b_compress(h, last_block, n, True)
    return struct.pack("<8Q", *h)[:outlen]


def py_blake2b(data, outlen=64, key=b""):
    param = struct.pack("<BBBB", outlen, len(key), 1, 1) + b"\x00" * 60
    return py_blake2b_param(data, param, outlen, key=key)


def py_blake2s_compress(h, block, t, last):
    v = list(h) + list(IV_S)
    v[12] ^= t & MASK32
    v[13] ^= (t >> 32) & MASK32
    if last:
        v[14] ^= MASK32
    m = struct.unpack("<16I", block)
    for r in range(10):
        s = SIGMA[r]
        for a, b, c, d, x, y in (
            (0, 4, 8, 12, m[s[0]], m[s[1]]),
            (1, 5, 9, 13, m[s[2]], m[s[3]]),
            (2, 6, 10, 14, m[s[4]], m[s[5]]),
            (3, 7, 11, 15, m[s[6]], m[s[7]]),
            (0, 5, 10, 15, m[s[8]], m[s[9]]),
            (1, 6, 11, 12, m[s[10]], m[s[11]]),
            (2, 7, 8, 13, m[s[12]], m[s[13]]),
            (3, 4, 9, 14, m[s[14]], m[s[15]]),
        ):
            v[a] = (v[a] + v[b] + x) & MASK32
            v[d] = rotr32(v[d] ^ v[a], 16)
            v[c] = (v[c] + v[d]) & MASK32
            v[b] = rotr32(v[b] ^ v[c], 12)
            v[a] = (v[a] + v[b] + y) & MASK32
            v[d] = rotr32(v[d] ^ v[a], 8)
            v[c] = (v[c] + v[d]) & MASK32
            v[b] = rotr32(v[b] ^ v[c], 7)
    return [h[i] ^ v[i] ^ v[i + 8] for i in range(8)]


def py_blake2s_param(data, param_block, outlen, key=b""):
    assert len(param_block) == 32
    p = struct.unpack("<8I", param_block)
    h = [IV_S[i] ^ p[i] for i in range(8)]
    stream = (key.ljust(64, b"\x00") + data) if key else data
    n = len(stream)
    pos = 0
    while n - pos > 64:
        h = py_blake2s_compress(h, stream[pos:pos + 64], pos + 64, False)
        pos += 64
    last_block = stream[pos:].ljust(64, b"\x00")
    h = py_blake2s_compress(h, last_block, n, True)
    return struct.pack("<8I", *h)[:outlen]


def py_blake2s(data, outlen=32, key=b""):
    param = struct.pack("<BBBB", outlen, len(key), 1, 1) + b"\x00" * 28
    return py_blake2s_param(data, param, outlen, key=key)


def py_blake2xb(msg, key, xof_len, read_len):
    xof_param = 0xFFFFFFFF if xof_len == 0 else xof_len
    root_param = struct.pack("<BBBBIII", 64, len(key), 1, 1, 0, 0, xof_param) + b"\x00" * 48
    root = py_blake2b_param(msg, root_param, 64, key=key)
    limit = (1 << 32) * 64 if xof_len == 0 else xof_len
    assert read_len <= limit
    out = bytearray()
    node_offset = 0
    while len(out) < read_len:
        piece_len = min(64, limit - len(out))
        piece_param = (
            struct.pack("<BBBBIIIBB", piece_len, 0, 0, 0, 64, node_offset, xof_param, 0, 64)
            + b"\x00" * 46
        )
        out.extend(py_blake2b_param(root, piece_param, piece_len))
        node_offset += 1
    return bytes(out[:read_len])


def py_blake2xs(msg, key, xof_len, read_len):
    xof_param = 0xFFFF if xof_len == 0 else xof_len
    root_param = struct.pack("<BBBBIIH", 32, len(key), 1, 1, 0, 0, xof_param) + b"\x00" * 18
    root = py_blake2s_param(msg, root_param, 32, key=key)
    limit = (1 << 32) * 32 if xof_len == 0 else xof_len
    assert read_len <= limit
    out = bytearray()
    node_offset = 0
    while len(out) < read_len:
        piece_len = min(32, limit - len(out))
        piece_param = (
            struct.pack("<BBBBIIHBB", piece_len, 0, 0, 0, 32, node_offset, xof_param, 0, 32)
            + b"\x00" * 16
        )
        out.extend(py_blake2s_param(root, piece_param, piece_len))
        node_offset += 1
    return bytes(out[:read_len])


def hexs(b):
    return b.hex() or "-"


def rec(source, number, algo, size, key, msg, expected):
    return "V %s %d %s %d %s %s %s" % (
        source, number, algo, size, hexs(key), hexs(msg), hexs(expected)
    )


def parse_kat_txt(path):
    """Parses blake2b-kat.txt or blake2s-kat.txt into [(in_bytes, key_bytes, hash_bytes)]."""
    txt = open(path, encoding="ascii").read()
    out = []
    for block in txt.strip().split("\n\n"):
        fields = {}
        for ln in block.strip().splitlines():
            k, sep, v = ln.partition(":")
            assert sep == ":", ln
            fields[k.strip()] = v.strip()
        out.append((
            bytes.fromhex(fields["in"]),
            bytes.fromhex(fields["key"]),
            bytes.fromhex(fields["hash"]),
        ))
    assert len(out) == 256, (path, len(out))
    return out


def parse_go_table(path, varname):
    """Parses `var <varname> = []string{ ... }` from a Go test file."""
    txt = open(path, encoding="utf-8").read()
    m = re.search(r"var\s+" + re.escape(varname) + r"\s*=\s*\[\]string\{(.*?)\n\}", txt, re.S)
    assert m, (path, varname)
    vals = re.findall(r'"([0-9a-f]+)"', m.group(1))
    assert len(vals) == 256, (path, varname, len(vals))
    return [bytes.fromhex(v) for v in vals]


def parse_go_unknown_xof(path):
    """Parses the unknown-length expected hex constant in testHashes2X."""
    txt = open(path, encoding="utf-8").read()
    m = re.search(r'const\s+expected\s*=\s*"([0-9a-f]{128})"', txt)
    assert m, path
    return bytes.fromhex(m.group(1))


def check_hashlib_b(key, msg, size, expected):
    got = hashlib.blake2b(msg, digest_size=size, key=key).digest()
    assert got == expected, (len(key), len(msg), size, got.hex(), expected.hex())


def check_hashlib_s(key, msg, size, expected):
    got = hashlib.blake2s(msg, digest_size=size, key=key).digest()
    assert got == expected, (len(key), len(msg), size, got.hex(), expected.hex())


def build_python_extra():
    """Builds seeded random cases verified by Python's hashlib."""
    rng = random.Random(0x424C414B4532)
    out = []
    num = 0

    # BLAKE2b: every digest size 1..64 with varied key lengths (0, 1, 64) and block-boundary msgs.
    b_msg_lens = [0, 1, 127, 128, 129, 255, 256, 257]
    b_key_lens = [0, 1, 64]
    for size in range(1, 65):
        klen = b_key_lens[(size - 1) % len(b_key_lens)]
        mlen = b_msg_lens[(size - 1) % len(b_msg_lens)]
        key = bytes(rng.getrandbits(8) for _ in range(klen))
        msg = bytes(rng.getrandbits(8) for _ in range(mlen))
        digest = hashlib.blake2b(msg, digest_size=size, key=key).digest()
        num += 1
        out.append(("P", num, "b", size, key, msg, digest))

    # BLAKE2b: full grid of key lengths (0, 1, 64) x boundary msg lengths (0, 1, 127, 128, 129, 256).
    for klen in (0, 1, 64):
        for mlen in (0, 1, 127, 128, 129, 256):
            key = bytes(rng.getrandbits(8) for _ in range(klen))
            msg = bytes(rng.getrandbits(8) for _ in range(mlen))
            size = 64 if klen == 0 else (32 if klen == 1 else 48)
            digest = hashlib.blake2b(msg, digest_size=size, key=key).digest()
            num += 1
            out.append(("P", num, "b", size, key, msg, digest))

    # BLAKE2s: every digest size 1..32 with varied key lengths (0, 1, 32) and block-boundary msgs.
    s_msg_lens = [0, 1, 63, 64, 65, 127, 128, 129]
    s_key_lens = [0, 1, 32]
    for size in range(1, 33):
        klen = s_key_lens[(size - 1) % len(s_key_lens)]
        mlen = s_msg_lens[(size - 1) % len(s_msg_lens)]
        key = bytes(rng.getrandbits(8) for _ in range(klen))
        msg = bytes(rng.getrandbits(8) for _ in range(mlen))
        digest = hashlib.blake2s(msg, digest_size=size, key=key).digest()
        num += 1
        out.append(("P", num, "s", size, key, msg, digest))

    # BLAKE2s: full grid of key lengths (0, 1, 32) x boundary msg lengths (0, 1, 63, 64, 65, 128).
    for klen in (0, 1, 32):
        for mlen in (0, 1, 63, 64, 65, 128):
            key = bytes(rng.getrandbits(8) for _ in range(klen))
            msg = bytes(rng.getrandbits(8) for _ in range(mlen))
            size = 32 if klen == 0 else (16 if klen == 1 else 28)
            digest = hashlib.blake2s(msg, digest_size=size, key=key).digest()
            num += 1
            out.append(("P", num, "s", size, key, msg, digest))

    return out


def build_long_xof():
    """Builds long BLAKE2Xb and BLAKE2Xs vectors past 256 pieces using the verified Python port."""
    cases = [
        # (number, algo, xof_len, read_len, key, msg)
        (1, "xb", 20000, 20000, bytes(range(32)), b"blake2xb-known-20000"),
        (2, "xs", 65534, 65534, b"", b"blake2xs-known-65534"),
        (3, "xb", 0, 17000, b"", b"blake2xb-unknown-17000"),
        (4, "xs", 0, 9000, bytes(range(16)), b"blake2xs-unknown-9000"),
    ]
    out = []
    for num, algo, xof_len, read_len, key, msg in cases:
        if algo == "xb":
            expected = py_blake2xb(msg, key, xof_len, read_len)
        else:
            expected = py_blake2xs(msg, key, xof_len, read_len)
        out.append(("L", num, algo, xof_len, key, msg, expected))
    return out


def emit_limits():
    """Writes blake2_limits.txt for BLAKE2s past 2^32 bytes using Python's hashlib.blake2s."""
    piece_size = 1048576
    piece = bytes((k * 131 + 7) & 255 for k in range(piece_size))

    cases = [
        # 2^32 bytes exactly (unkeyed): the 32-bit low counter word wraps into t1 in finish.
        (1, 32, b"", 4096, 0, "unkeyed 2^32 bytes (4096 x 1 MiB): counter wraps in finish"),
        # 2^32 + 65 bytes (keyed): counter wraps in update and update_secret.
        (2, 32, bytes(range(32)), 4096, 65, "keyed 2^32 + 65 bytes (4096 x 1 MiB + 65): counter wraps in update / update_secret"),
    ]

    print("# Counter-limit test vectors for BLAKE2s past 2^32 bytes (4 GiB).")
    print("# packages/vx_crypto/tests/vectors/blake2.py --limits made this file.")
    print("# Oracle: Python %s hashlib.blake2s (reference C implementation)." % platform.python_version())
    print("# Piece rule: byte k of each 1 MiB piece (0 <= k < 1048576) is (k * 131 + 7) & 255;")
    print("# the tail is the first <tail> bytes of the same piece.")
    print('# Format: C <number> <size> <key> <pieces> <tail> <expected>. Bytes are hex, "-" is empty.')

    for num, size, key, pieces, tail, comment in cases:
        h = hashlib.blake2s(digest_size=size, key=key)
        for _ in range(pieces):
            h.update(piece)
        if tail > 0:
            h.update(piece[:tail])
        digest = h.digest()
        print("# %s." % comment)
        print("C %d %d %s %d %d %s" % (num, size, hexs(key), pieces, tail, hexs(digest)))


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--limits":
        emit_limits()
        return
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ref_dir = sys.argv[1]
    go_dir = sys.argv[2]

    kat_b_txt = parse_kat_txt(os.path.join(ref_dir, "blake2b-kat.txt"))
    kat_s_txt = parse_kat_txt(os.path.join(ref_dir, "blake2s-kat.txt"))
    kat_json = json.load(open(os.path.join(ref_dir, "blake2-kat.json"), encoding="ascii"))

    go_b_test = os.path.join(go_dir, "blake2b", "blake2b_test.go")
    go_s_test = os.path.join(go_dir, "blake2s", "blake2s_test.go")
    go_b_hashes = parse_go_table(go_b_test, "hashes")
    go_b_2x = parse_go_table(go_b_test, "hashes2X")
    go_b_unknown = parse_go_unknown_xof(go_b_test)
    go_s_hashes = parse_go_table(go_s_test, "hashes")
    go_s_128 = parse_go_table(go_s_test, "hashes128")
    go_s_2x = parse_go_table(go_s_test, "hashes2X")
    go_s_unknown = parse_go_unknown_xof(go_s_test)

    def json_entries(name, keyed):
        out = []
        for x in kat_json:
            if x["hash"] == name and bool(x["key"]) == keyed:
                out.append((
                    bytes.fromhex(x["in"]),
                    bytes.fromhex(x["key"]),
                    bytes.fromhex(x["out"]),
                ))
        assert len(out) == 256, (name, keyed, len(out))
        return out

    kat_b_unkeyed = json_entries("blake2b", False)
    kat_b_keyed = json_entries("blake2b", True)
    kat_s_unkeyed = json_entries("blake2s", False)
    kat_s_keyed = json_entries("blake2s", True)
    kat_xb_unkeyed = json_entries("blake2xb", False)
    kat_xb_keyed = json_entries("blake2xb", True)
    kat_xs_unkeyed = json_entries("blake2xs", False)
    kat_xs_keyed = json_entries("blake2xs", True)

    # Cross-check blake2*-kat.txt, blake2-kat.json, and Go's test tables.
    assert kat_b_txt == kat_b_keyed
    assert kat_s_txt == kat_s_keyed
    assert [h for (_, _, h) in kat_b_txt] == go_b_hashes
    assert [h for (_, _, h) in kat_s_txt] == go_s_hashes
    assert [h for (_, _, h) in kat_xb_keyed] == go_b_2x
    assert [h for (_, _, h) in kat_xs_keyed] == go_s_2x

    # Verify RFC 7693 Appendices A and B with hashlib and with the pure Python port.
    rfc_b = bytes.fromhex(RFC7693_BLAKE2B_ABC)
    rfc_s = bytes.fromhex(RFC7693_BLAKE2S_ABC)
    check_hashlib_b(b"", b"abc", 64, rfc_b)
    check_hashlib_s(b"", b"abc", 32, rfc_s)
    assert py_blake2b(b"abc", 64, b"") == rfc_b
    assert py_blake2s(b"abc", 32, b"") == rfc_s

    # Verify the pure Python port against hashlib on every KAT vector and against blake2-kat.json
    # on every BLAKE2Xb and BLAKE2Xs entry (plus Go's unknown-length XOF vectors) before using it.
    for msg, key, expected in kat_b_unkeyed + kat_b_txt:
        check_hashlib_b(key, msg, 64, expected)
        got = py_blake2b(msg, 64, key)
        if got != expected:
            sys.exit("pure Python BLAKE2b disagreed with KAT/hashlib: len=%d key=%d" % (len(msg), len(key)))

    for msg, key, expected in kat_s_unkeyed + kat_s_txt:
        check_hashlib_s(key, msg, 32, expected)
        got = py_blake2s(msg, 32, key)
        if got != expected:
            sys.exit("pure Python BLAKE2s disagreed with KAT/hashlib: len=%d key=%d" % (len(msg), len(key)))

    for msg, key, expected in kat_xb_unkeyed + kat_xb_keyed:
        got = py_blake2xb(msg, key, len(expected), len(expected))
        if got != expected:
            sys.exit("pure Python BLAKE2Xb disagreed with blake2-kat.json: len=%d key=%d" % (len(msg), len(key)))

    for msg, key, expected in kat_xs_unkeyed + kat_xs_keyed:
        got = py_blake2xs(msg, key, len(expected), len(expected))
        if got != expected:
            sys.exit("pure Python BLAKE2Xs disagreed with blake2-kat.json: len=%d key=%d" % (len(msg), len(key)))

    b_key = bytes(range(64))
    s_key = bytes(range(32))
    full_256 = bytes(range(256))
    if py_blake2xb(full_256, b_key, 0, len(go_b_unknown)) != go_b_unknown:
        sys.exit("pure Python BLAKE2Xb disagreed with Go unknown-length vector")
    if py_blake2xs(full_256, s_key, 0, len(go_s_unknown)) != go_s_unknown:
        sys.exit("pure Python BLAKE2Xs disagreed with Go unknown-length vector")

    print(HEADER)

    # Source R: RFC 7693 Appendices A and B.
    print(rec("R", 1, "b", 64, b"", b"abc", rfc_b))
    print(rec("R", 2, "s", 32, b"", b"abc", rfc_s))

    # Source B: BLAKE2b KAT (256 unkeyed + 256 keyed).
    num = 0
    for msg, key, expected in kat_b_unkeyed + kat_b_txt:
        num += 1
        print(rec("B", num, "b", 64, key, msg, expected))

    # Source S: BLAKE2s KAT (256 unkeyed + 256 keyed).
    num = 0
    for msg, key, expected in kat_s_unkeyed + kat_s_txt:
        num += 1
        print(rec("S", num, "s", 32, key, msg, expected))

    # Source M: Go blake2s hashes128 (256 keyed BLAKE2s-128).
    for idx, expected in enumerate(go_s_128):
        msg = bytes(range(idx))
        check_hashlib_s(s_key, msg, 16, expected)
        print(rec("M", idx + 1, "m", 16, s_key, msg, expected))

    # Source X: BLAKE2Xb KAT (256 unkeyed + 256 keyed).
    num = 0
    for msg, key, expected in kat_xb_unkeyed + kat_xb_keyed:
        num += 1
        print(rec("X", num, "xb", len(expected), key, msg, expected))

    # Source Y: BLAKE2Xs KAT (256 unkeyed + 256 keyed).
    num = 0
    for msg, key, expected in kat_xs_unkeyed + kat_xs_keyed:
        num += 1
        print(rec("Y", num, "xs", len(expected), key, msg, expected))

    # Source U: Go TestHashes2X unknown-length vectors.
    print(rec("U", 1, "xb", 0, b_key, full_256, go_b_unknown))
    print(rec("U", 2, "xs", 0, s_key, full_256, go_s_unknown))

    # Source P: Python hashlib extra vectors.
    for source, n, algo, size, key, msg, expected in build_python_extra():
        print(rec(source, n, algo, size, key, msg, expected))

    # Source L: long BLAKE2Xb and BLAKE2Xs vectors past 256 pieces.
    for source, n, algo, size, key, msg, expected in build_long_xof():
        print(rec(source, n, algo, size, key, msg, expected))


if __name__ == "__main__":
    main()
