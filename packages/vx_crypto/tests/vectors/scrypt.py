#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of PBKDF2 and scrypt as the text records that
tests/frontend/pass/packages/vx_crypto_scrypt.vx reads.

Usage:
  scrypt.py <rfc7914.txt> <go-crypto folder> <wycheproof folder> > scrypt.txt
  scrypt.py --limits > scrypt_limits.txt

The folders are the ones in runs/upstream: go-crypto/ and wycheproof/.

- rfc7914.txt is RFC 7914, from https://www.rfc-editor.org/rfc/rfc7914.txt. The script reads its
  sections 8 (Salsa20/8), 9 (BlockMix), 10 (ROMix), 11 (PBKDF2-HMAC-SHA-256) and 12 (scrypt).
- The Go folder is golang.org/x/crypto at commit 9fdfd382df7f (BSD-3-Clause, Copyright The Go
  Authors). The script reads pbkdf2/pbkdf2_test.go (the vectors of SHA-256, "sha256TestVectors")
  and scrypt/scrypt_test.go (the vectors "good").
- The Wycheproof folder is the one at commit cb2308fa39a7 (Apache-2.0). The script reads
  pbkdf2_hmacsha256_test.json and pbkdf2_hmacsha512_test.json in it.

Each record is one line. Bytes are hex, and "-" is no bytes. The source is R for RFC 7914, G for
Go, A for Wycheproof PBKDF2-HMAC-SHA-256, B for Wycheproof PBKDF2-HMAC-SHA-512 and X for a vector
that this project added. The hash is 224, 256, 384 or 512.

  S <n> <input> <output>                                          Salsa20/8 of 64 bytes
  M <n> <r> <input> <output>                                      BlockMix of 128 * r bytes
  O <n> <r> <log_n> <input> <output>                              ROMix of 128 * r bytes
  P <source> <n> <hash> <password> <salt> <iterations> <key>      PBKDF2
  H <source> <n> <hash> <password> <salt> <iterations> <length> <sha256 of the key>
                                                                  PBKDF2 with a long key
  K <source> <n> <password> <salt> <log_n> <r> <p> <key>          scrypt
  E <source> <n> <log_n> <r> <p> <length> <code>                  scrypt parameters that fail
  Q <source> <n> <hash> <iterations> <length> <code>              PBKDF2 parameters that fail

The code is b for BadParameters, m for TooMuchMemory and x for no error: the program only checks
that the parameters pass, and it does not run scrypt with them.

The script computes each key again with hashlib (OpenSSL), and a vector that disagrees stops the
script. So a mistake in the parser or in a vector cannot reach the file. The records E and Q have
no outside program as an oracle: the script lists them, and each has a comment with its source.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

HASHES = {224: "sha224", 256: "sha256", 384: "sha384", 512: "sha512"}
BLOCK = {224: 64, 256: 64, 384: 128, 512: 128}
PBKDF2_MAX_OUTPUT_BYTES = 4194304  # the constant in pbkdf2.vx
MAX_SCRYPT_MEMORY_BYTES = 1 << 30  # the constant in scrypt.vx

HEADER = """# Test vectors for PBKDF2 and scrypt. packages/vx_crypto/tests/vectors/scrypt.py made this file.
# Source R: RFC 7914 sections 8 to 12 (Salsa20/8, BlockMix, ROMix, PBKDF2-HMAC-SHA-256, scrypt).
# Source G: golang.org/x/crypto at 9fdfd382df7f (BSD-3-Clause, Copyright The Go Authors): the vectors
#   "sha256TestVectors" of pbkdf2/pbkdf2_test.go, and "good" and "bad" of scrypt/scrypt_test.go.
#   Its vectors for SHA-1 are not here: vx_pqc has no SHA-1.
# Source A: Wycheproof pbkdf2_hmacsha256_test.json at cb2308fa39a7 (Apache-2.0).
# Source B: Wycheproof pbkdf2_hmacsha512_test.json at cb2308fa39a7 (Apache-2.0).
# Source X: vectors that this project added. hashlib (OpenSSL) gave the keys of P, H and K. The
#   records E and Q (parameters that fail) have no outside program as an oracle: they follow the
#   rules of RFC 7914 section 2 and of Go's scrypt.Key, which pbkdf2.vx and scrypt.vx say.
# Format: see the doc string of scrypt.py. Bytes are hex, "-" is no bytes."""


def hexs(b):
    return b.hex() or "-"


def fill(n, seed):
    """n bytes that depend on the seed. They are the same on each run."""
    return bytes((i * 7 + seed * 13 + 3) & 255 for i in range(n))


# ---------------------------------------------------------------- the oracle -------------------

def pbkdf2_oracle(bits, pw, salt, iterations, length):
    return hashlib.pbkdf2_hmac(HASHES[bits], pw, salt, iterations, length)


def scrypt_oracle(pw, salt, log_n, r, p, length):
    return hashlib.scrypt(pw, salt=salt, n=1 << log_n, r=r, p=p, dklen=length, maxmem=(1 << 31) - 2)


def openssl_version():
    return subprocess.check_output(["openssl", "version"], text=True).strip()


def openssl_scrypt_oracle(pw, salt, log_n, r, p, length, maxmem_bytes):
    out = subprocess.check_output(
        [
            "openssl",
            "kdf",
            "-keylen",
            str(length),
            "-kdfopt",
            "hexpass:" + pw.hex(),
            "-kdfopt",
            "hexsalt:" + salt.hex(),
            "-kdfopt",
            "n:" + str(1 << log_n),
            "-kdfopt",
            "r:" + str(r),
            "-kdfopt",
            "p:" + str(p),
            "-kdfopt",
            "maxmem_bytes:" + str(maxmem_bytes),
            "SCRYPT",
        ],
        text=True,
    )
    return bytes.fromhex(out.strip().replace(":", ""))


def p_record(source, number, bits, pw, salt, iterations, key):
    assert pbkdf2_oracle(bits, pw, salt, iterations, len(key)) == key, (source, number)
    return "P %s %d %d %s %s %d %s" % (source, number, bits, hexs(pw), hexs(salt), iterations, hexs(key))


def k_record(source, number, pw, salt, log_n, r, p, key):
    assert scrypt_oracle(pw, salt, log_n, r, p, len(key)) == key, (source, number)
    return "K %s %d %s %s %d %d %d %s" % (source, number, hexs(pw), hexs(salt), log_n, r, p, hexs(key))


# ------------------------------------------------------------------ RFC 7914 -------------------

def rfc_text(path):
    text = open(path, encoding="ascii").read()
    keep = []
    for ln in text.split("\n"):
        ln = ln.replace("\r", "").replace("\f", "")
        if ln.startswith("Percival") or ln.startswith("RFC 7914"):
            continue
        keep.append(ln)
    return "\n".join(keep)


def section(text, start, stop):
    """The text from the last heading `start` (the first one is in the table of contents) to `stop`."""
    a = text.rindex(start)
    b = text.index(stop, a)
    return text[a:b]


def hex_bytes(text):
    return bytes(int(x, 16) for x in re.findall(r"\b[0-9a-f]{2}\b", text))


def rfc_records(path):
    text = rfc_text(path)
    out = []
    # Section 8: one input and one output of 64 bytes.
    sec = section(text, "8.  Test Vectors for Salsa20/8 Core", "9.  Test Vectors for scryptBlockMix")
    inp, outp = re.search(r"INPUT:(.*)OUTPUT:(.*)", sec, re.S).groups()
    inp, outp = hex_bytes(inp), hex_bytes(outp)
    assert len(inp) == 64 and len(outp) == 64
    out.append("S 8 %s %s" % (hexs(inp), hexs(outp)))
    # Section 9: r = 1, and the blocks B[0] and B[1] of 64 bytes.
    sec = section(text, "9.  Test Vectors for scryptBlockMix", "10.  Test Vectors for scryptROMix")
    inp, outp = re.search(r"INPUT(.*)OUTPUT(.*)", sec, re.S).groups()
    inp = hex_bytes(re.sub(r"B'?\[\d\]\s*=", "", inp))
    outp = hex_bytes(re.sub(r"B'?\[\d\]\s*=", "", outp))
    assert len(inp) == 128 and len(outp) == 128
    out.append("M 9 1 %s %s" % (hexs(inp), hexs(outp)))
    # Section 10: r = 1 and N = 16.
    sec = section(text, "10.  Test Vectors for scryptROMix", "11.  Test Vectors for PBKDF2")
    inp, outp = re.search(r"INPUT:(.*)OUTPUT:(.*)", sec, re.S).groups()
    inp, outp = hex_bytes(re.sub(r"B =", "", inp)), hex_bytes(re.sub(r"B =", "", outp))
    assert len(inp) == 128 and len(outp) == 128
    out.append("O 10 1 4 %s %s" % (hexs(inp), hexs(outp)))
    # Section 11: PBKDF2-HMAC-SHA-256.
    sec = section(text, "11.  Test Vectors for PBKDF2 with HMAC-SHA-256", "12.  Test Vectors for scrypt")
    found = re.findall(r'PBKDF2-HMAC-SHA-256 \(P="([^"]*)",\s*S="([^"]*)",\s*c=(\d+),\s*dkLen=(\d+)\) =((?:\s+[0-9a-f]{2})+)', sec)
    assert len(found) == 2, found
    for n, (pw, salt, c, dk_len, dk) in enumerate(found, 1):
        key = hex_bytes(dk)
        assert len(key) == int(dk_len)
        out.append(p_record("R", n, 256, pw.encode(), salt.encode(), int(c), key))
    # Section 12: scrypt.
    sec = section(text, "12.  Test Vectors for scrypt", "13.  Test Vectors for PKCS#8")
    found = re.findall(r'scrypt \(P="([^"]*)", S="([^"]*)",\s*N=(\d+), r=(\d+), p=(\d+), dkLen=(\d+)\) =((?:\s+[0-9a-f]{2})+)', sec.replace("dklen", "dkLen"))
    assert len(found) == 4, found
    for n, (pw, salt, big_n, r, p, dk_len, dk) in enumerate(found, 1):
        key = hex_bytes(dk)
        assert len(key) == int(dk_len)
        log_n = int(big_n).bit_length() - 1
        assert 1 << log_n == int(big_n)
        out.append(k_record("R", n, pw.encode(), salt.encode(), log_n, int(r), int(p), key))
    return out


# ------------------------------------------------------------------------- Go ------------------

GO_STRING = r'"((?:[^"\\]|\\.)*)"'


def go_string(s):
    """The bytes of a Go string with the escapes that the two test files use: \\000 and \\\\."""
    out = bytearray()
    i = 0
    while i < len(s):
        if s[i] == "\\":
            if s[i + 1] == "\\":
                out.append(92)
                i += 2
            else:
                out.append(int(s[i + 1:i + 4], 8))
                i += 4
        else:
            out.append(ord(s[i]))
            i += 1
    return bytes(out)


def strip_go_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def go_bytes(body):
    return bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]+)", body))


def go_pbkdf2_records(folder):
    text = open(os.path.join(folder, "pbkdf2", "pbkdf2_test.go"), encoding="utf-8").read()
    a = text.index("var sha256TestVectors")
    b = text.index("func testHash")
    body = strip_go_comments(text[a:b])
    found = re.findall(r"\{\s*" + GO_STRING + r",\s*" + GO_STRING + r",\s*(\d+),\s*\[\]byte\{([^}]*)\}", body)
    out = []
    for n, (pw, salt, c, key) in enumerate(found, 1):
        out.append(p_record("G", n, 256, go_string(pw), go_string(salt), int(c), go_bytes(key)))
    return out


def go_scrypt_records(folder):
    text = open(os.path.join(folder, "scrypt", "scrypt_test.go"), encoding="utf-8").read()
    a = text.index("var good = []testVector")
    b = text.index("var bad = []testVector")
    body = strip_go_comments(text[a:b])
    found = re.findall(r"\{\s*" + GO_STRING + r",\s*" + GO_STRING + r",\s*(\d+),\s*(\d+),\s*(\d+),\s*\[\]byte\{([^}]*)\}", body)
    out = []
    for n, (pw, salt, big_n, r, p, key) in enumerate(found, 1):
        log_n = int(big_n).bit_length() - 1
        assert 1 << log_n == int(big_n)
        out.append(k_record("G", n, go_string(pw), go_string(salt), log_n, int(r), int(p), go_bytes(key)))
    # The 8 vectors of "bad", with the same numbers, as far as the API of this package can say them.
    # This package takes log_n, so N = 0 and N = 7 (not a power of 2) cannot be said. The script
    # checks that the file has these 8 lines, so that the list below stays the list of Go.
    bad = strip_go_comments(text[b:text.index("func TestKey")])
    assert len(re.findall(r'\{"p", "s", ', bad)) == 8
    max_half = (1 << 30) - 1  # maxInt / 2 for an i32: 1073741823
    out += [
        # Go: {"p", "s", 0, 1, 1}  N == 0.  The nearest log_n is -1.
        "E G 1 -1 1 1 32 b",
        # Go: {"p", "s", 1, 1, 1}  N == 1, so log_n is 0.
        "E G 2 0 1 1 32 b",
        # Go: {"p", "s", 7, 8, 1}  N is not a power of 2. log_n cannot say this. The test program
        # says log_n = 3 and 4 with r = 8, which are good, in the records of source X.
        # Go: {"p", "s", 16, maxInt / 2, maxInt / 2}  p * r too large.
        "E G 4 4 %d %d 32 b" % (max_half, max_half),
        # Go: {"p", "s", 2, 0, 1}  r too small.
        "E G 5 1 0 1 32 b",
        # Go: {"p", "s", 2, 1, 0}  p too small.
        "E G 6 1 1 0 32 b",
        # Go: {"p", "s", 2, -1, 1}  r is negative.
        "E G 7 1 -1 1 32 b",
        # Go: {"p", "s", 2, 1, -1}  p is negative.
        "E G 8 1 1 -1 32 b",
    ]
    return out


# ------------------------------------------------------------------ Wycheproof -----------------

def wycheproof_records(folder):
    out = []
    for source, bits in (("A", 256), ("B", 512)):
        path = os.path.join(folder, "pbkdf2_hmacsha%d_test.json" % bits)
        data = json.load(open(path, encoding="utf-8"))
        for group in data["testGroups"]:
            for t in group["tests"]:
                assert t["result"] == "valid"
                key = bytes.fromhex(t["dk"])
                assert len(key) == t["dkLen"]
                out.append(p_record(source, t["tcId"], bits, bytes.fromhex(t["password"]),
                                    bytes.fromhex(t["salt"]), t["iterationCount"], key))
    return out


# -------------------------------------------------------------------- this project -------------

def extra_pbkdf2():
    out = []
    n = 0
    for bits in (224, 256, 384, 512):
        h = hashlib.new(HASHES[bits]).digest_size
        block = BLOCK[bits]
        cases = [(b"", b"", 1, h)]
        # Key lengths around one hash and around two. The first block is T_1, and then T_2.
        for length in (1, h - 1, h, h + 1, 2 * h, 2 * h + 1, 3 * h - 1):
            cases.append((fill(5, 1), fill(8, 2), 2, length))
        # Passwords around the block of the hash: a key above the block is hashed first.
        for pw_len in (block - 1, block, block + 1, 2 * block):
            cases.append((fill(pw_len, 3), fill(16, 4), 3, h))
        # 257 blocks: the second byte of the block number is not 0.
        cases.append((fill(9, 5), fill(3, 6), 1, 257 * h))
        cases.append((fill(9, 5), fill(3, 6), 100, 70))
        # A salt that is longer than a block, and a salt of 1 byte.
        cases.append((fill(4, 7), fill(block + 3, 8), 2, h))
        cases.append((fill(4, 7), b"\x00", 2, h))
        for pw, salt, c, length in cases:
            n += 1
            out.append(p_record("X", n, bits, pw, salt, c, pbkdf2_oracle(bits, pw, salt, c, length)))
    return out


def extra_long_pbkdf2():
    """A key as long as the limit, with 1 round: the block numbers go up to 65536 and above."""
    out = []
    for n, bits in enumerate((256, 224, 512), 1):
        pw, salt = b"password", b"salt"
        key = pbkdf2_oracle(bits, pw, salt, 1, PBKDF2_MAX_OUTPUT_BYTES)
        out.append("H X %d %d %s %s 1 %d %s" % (n, bits, hexs(pw), hexs(salt), PBKDF2_MAX_OUTPUT_BYTES,
                                                 hashlib.sha256(key).hexdigest()))
    return out


def extra_scrypt():
    out = []
    # (password, salt, log_n, r, p, length)
    cases = [
        (b"", b"", 1, 1, 1, 1),
        (b"a", b"b", 1, 1, 1, 32),
        (fill(7, 1), fill(9, 2), 2, 2, 3, 33),
        (fill(7, 1), fill(9, 2), 3, 1, 5, 31),
        (fill(20, 3), fill(5, 4), 4, 3, 2, 100),
        (fill(20, 3), fill(5, 4), 5, 4, 1, 129),
        (fill(100, 5), fill(200, 6), 6, 2, 1, 64),
        (b"pass\x00word", b"sa\x00lt", 8, 8, 2, 40),
        # The most that RFC 7914 section 2 allows for r = 1: N = 2^15 is less than 2^16.
        (b"limit", b"r1", 15, 1, 1, 32),
        # r = 16 and a big r with a small N.
        (fill(3, 7), fill(3, 8), 6, 16, 1, 32),
        (fill(3, 7), fill(3, 8), 3, 30, 1, 17),
        # N = 2^12 with r = 8 and p = 2.
        (b"x", b"y", 12, 8, 2, 64),
        # 128 * r * p > 4 MiB (PBKDF2_MAX_OUTPUT_BYTES): scrypt uses internal PBKDF2 up to 1 GiB.
        (b"large-rp", b"salt", 1, 1, 32769, 32),
        (b"large-rp-r8", b"salt", 1, 8, 4097, 32),
    ]
    for n, (pw, salt, log_n, r, p, length) in enumerate(cases, 1):
        out.append(k_record("X", n, pw, salt, log_n, r, p, scrypt_oracle(pw, salt, log_n, r, p, length)))
    return out


def extra_errors():
    """Parameters that fail. The rules are in check_scrypt_parameters (scrypt.vx)."""
    out = []
    n = 0
    max_n_r1 = 15

    def e(log_n, r, p, length, code, why):
        nonlocal n
        n += 1
        out.append("# " + why)
        out.append("E X %d %d %d %d %d %s" % (n, log_n, r, p, length, code))

    e(0, 1, 1, 32, "b", "log_n 0 is N = 1: N must be more than 1.")
    e(1, 1, 1, 32, "x", "log_n 1 is the smallest that works.")
    e(31, 2, 1, 32, "b", "log_n 31 is above 30. The memory rule would say too much memory, so only log_n says no.")
    e(30, 2, 1, 32, "m", "log_n 30 is the largest, and r = 2 is long enough for the rule N < 2^(16 r).")
    e(-1, 1, 1, 32, "b", "A negative log_n.")
    e(2, 0, 1, 32, "b", "r = 0.")
    e(2, -5, 1, 32, "b", "A negative r.")
    e(2, 1, 0, 32, "b", "p = 0.")
    e(2, 1, -5, 32, "b", "A negative p.")
    e(2, 1, 1, 0, "b", "A key length of 0.")
    e(2, 1, 1, -1, "b", "A negative key length.")
    e(2, 1, 1, PBKDF2_MAX_OUTPUT_BYTES, "x", "The longest key.")
    e(2, 1, 1, PBKDF2_MAX_OUTPUT_BYTES + 1, "b", "A key that is 1 byte too long.")
    e(2, 1, 1, 2147483647, "b", "The largest i32 for the key length.")
    e(4, 1 << 15, 1 << 15, 32, "b", "r * p = 2^30 is not below 2^30. The memory rule would say too much memory.")
    e(4, 1, (1 << 30) - 1, 32, "m", "r * p = 2^30 - 1 is below 2^30, and the block B is far above the limit.")
    e(4, 2147483647, 1, 32, "b", "The largest i32 for r: it needs no wrap in 128 * r.")
    e(4, 1, 2147483647, 32, "b", "The largest i32 for p.")
    e(max_n_r1, 1, 1, 32, "x", "N = 2^15 is the largest for r = 1: N is less than 2^16.")
    e(max_n_r1 + 1, 1, 1, 32, "b", "N = 2^16 is not less than 2^(16 r) for r = 1.")
    e(20, 8, 1, 32, "x", "The memory is 128 * 8 * 2^20 = 2^30 = the limit: allowed.")
    e(21, 8, 1, 32, "m", "The memory is 2^31 bytes.")
    e(20, 9, 1, 32, "m", "The memory is 1.125 GiB.")
    e(30, 8, 1, 32, "m", "log_n 30 with r = 8.")
    e(23, 1 << 15, 1, 32, "m", "A large r with a large N: 128 * r * N is 2^45, more than an i32 holds.")
    e(1, 1, 1 << 23, 32, "x", "The block B has 128 * 1 * 2^23 = 2^30 bytes: the limit, so allowed.")
    e(1, 1, (1 << 23) + 1, 32, "m", "The block B is 128 bytes above the limit, and the table is small.")
    e(1, 2, 1 << 23, 32, "m", "The block B is 2^31 bytes.")
    e(1, 1 << 22, 1, 32, "x", "r = 2^22 and N = 2: the table is 128 * 2^22 * 2 = 2^30 bytes, the limit.")
    e(1, 1 << 23, 1, 32, "m", "r = 2^23 and N = 2: the table is 2^31 bytes.")
    return out


def extra_pbkdf2_errors():
    out = []
    n = 0
    for bits, iterations, length, code, why in (
        (256, 0, 32, "b", "0 rounds."),
        (256, -1, 32, "b", "A negative count of rounds."),
        (256, 1, 0, "b", "A key length of 0."),
        (256, 1, -1, "b", "A negative key length."),
        (256, 1, PBKDF2_MAX_OUTPUT_BYTES + 1, "b", "A key that is 1 byte too long."),
        (224, 1, 2147483647, "b", "The largest i32 for the key length."),
        (512, 2147483647, 0, "b", "The largest i32 for the count: the key length still fails."),
        (384, 0, PBKDF2_MAX_OUTPUT_BYTES, "b", "0 rounds with a good length."),
    ):
        n += 1
        out.append("# " + why)
        out.append("Q X %d %d %d %d %s" % (n, bits, iterations, length, code))
    return out


def limit_records():
    """The two 1 GiB limit vectors of scrypt, computed with OpenSSL."""
    ver = openssl_version()
    py_ver = "%d.%d.%d" % sys.version_info[:3]
    lines = [
        "# Memory-limit test vectors for scrypt (1 GiB block B and 1 GiB ROMix table).",
        "# packages/vx_crypto/tests/vectors/scrypt.py --limits made this file.",
        "# Oracle: %s (`openssl kdf ... SCRYPT`)." % ver,
        "# Record 1 is also verified with Python %s `hashlib.scrypt`." % py_ver,
        '# Format: K <source> <n> <password> <salt> <log_n> <r> <p> <key>. Bytes are hex, "-" is no bytes.',
    ]
    # 1: log_n = 1, r = 1, p = 2^23. Block B is 128 * 1 * 2^23 = 1 GiB.
    # Initial PBKDF2-HMAC-SHA-256 produces 2^25 blocks, so block numbers go past 2^24
    # and exercise the top byte of INT(i).
    pw1, salt1 = b"limit-b", b"salt"
    k1 = openssl_scrypt_oracle(pw1, salt1, 1, 1, 1 << 23, 32, 2 * MAX_SCRYPT_MEMORY_BYTES)
    assert scrypt_oracle(pw1, salt1, 1, 1, 1 << 23, 32) == k1
    lines.append("# log_n 1, r 1, p 2^23: block B is 1 GiB, and PBKDF2 block numbers go past 2^24.")
    lines.append("K X 1 %s %s 1 1 %d %s" % (hexs(pw1), hexs(salt1), 1 << 23, hexs(k1)))
    # 2: log_n = 1, r = 2^22, p = 1. The ROMix table is 128 * 2^22 * 2 = 1 GiB.
    # OpenSSL requires maxmem_bytes >= 128 * r * (N + p + 2), which is 2.5 GiB here.
    pw2, salt2 = b"limit-r", b"salt"
    k2 = openssl_scrypt_oracle(pw2, salt2, 1, 1 << 22, 1, 32, 3 * MAX_SCRYPT_MEMORY_BYTES)
    lines.append("# log_n 1, r 2^22, p 1: the ROMix table is 1 GiB.")
    lines.append("K X 2 %s %s 1 %d 1 %s" % (hexs(pw2), hexs(salt2), 1 << 22, hexs(k2)))
    return lines


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--limits":
        print("\n".join(limit_records()))
        return
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    rfc, go_folder, wycheproof_folder = sys.argv[1:4]
    lines = [HEADER]
    lines += rfc_records(rfc)
    lines += go_pbkdf2_records(go_folder)
    lines += go_scrypt_records(go_folder)
    lines += wycheproof_records(wycheproof_folder)
    lines += extra_pbkdf2()
    lines += extra_long_pbkdf2()
    lines += extra_scrypt()
    lines += extra_errors()
    lines += extra_pbkdf2_errors()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
