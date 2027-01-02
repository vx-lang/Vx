#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of PBKDF2 and scrypt as the text records that
tests/frontend/pass/packages/vx_crypto_scrypt.vx reads.

Usage:
  scrypt.py <rfc7914.txt> <wycheproof-folder> > scrypt.txt
  scrypt.py --limits > scrypt_limits.txt

- rfc7914.txt is RFC 7914. The script reads sections 8 (Salsa20/8), 9 (BlockMix), 10 (ROMix),
  11 (PBKDF2-HMAC-SHA-256), and 12 (scrypt).
- The Wycheproof folder holds pbkdf2_hmacsha256_test.json and pbkdf2_hmacsha512_test.json from
  C2SP/wycheproof at commit cb2308fa39a7 (Apache-2.0).

Each record is one line. Bytes are hex, and "-" is no bytes. The source is R for RFC 7914, A for
Wycheproof PBKDF2-HMAC-SHA-256, B for Wycheproof PBKDF2-HMAC-SHA-512, and X for a vector of this
project. The hash is 224, 256, 384, or 512.

  S <n> <input> <output>                                          Salsa20/8 of 64 bytes
  M <n> <r> <input> <output>                                      BlockMix of 128 * r bytes
  O <n> <r> <log_n> <input> <output>                              ROMix of 128 * r bytes
  P <source> <n> <hash> <password> <salt> <iterations> <key>      PBKDF2
  H <source> <n> <hash> <password> <salt> <iterations> <length> <sha256 of the key>
                                                                  PBKDF2 with a long key
  K <source> <n> <password> <salt> <log_n> <r> <p> <key>          scrypt
  E <source> <n> <log_n> <r> <p> <length> <code>                  scrypt parameters that fail
  Q <source> <n> <hash> <iterations> <length> <code>              PBKDF2 parameters that fail

The code is b for BadParameters, m for TooMuchMemory, and x for no error. For code x, the test
program checks only that the parameters pass and does not run scrypt.

The script computes each key with OpenSSL (through `cryptography`) and with the plain Python code
below (on top of `hashlib` SHA-2 only). It stops if they disagree or if an RFC or Wycheproof
vector disagrees. The plain Python scrypt skips K R 4 (N = 1048576, r = 8, p = 1) because that
case needs about 12 minutes in plain Python. OpenSSL still checks K R 4. The plain Python code
also checks Salsa20/8, BlockMix, and ROMix of RFC 7914. Records E and Q have no outside oracle.
"""
import hashlib
import json
import os
import re
import struct
import subprocess
import sys

HASHES = {224: "sha224", 256: "sha256", 384: "sha384", 512: "sha512"}
BLOCK = {224: 64, 256: 64, 384: 128, 512: 128}
PBKDF2_MAX_OUTPUT_BYTES = 4194304  # the constant in pbkdf2.vx
SCRYPT_MAX_MEMORY_BYTES = 1 << 30  # the constant in scrypt.vx

# Plain Python scrypt checks every case with r * p * N <= 131072 (under 15 seconds each).
# Skipped plain Python scrypt case:
# - K R 4 (RFC 7914 section 12 vector 4: N = 1048576, r = 8, p = 1, r * p * N = 8388608),
#   which needs about 12 minutes in plain Python. OpenSSL still checks it.
PLAIN_SCRYPT_MAX_WORK = 1 << 17

HEADER = """# Test vectors for PBKDF2 and scrypt. packages/vx_crypto/tests/vectors/scrypt.py made this file.
# Source R: RFC 7914 sections 8 to 12 (Salsa20/8, BlockMix, ROMix, PBKDF2-HMAC-SHA-256, scrypt).
# Source A: Wycheproof pbkdf2_hmacsha256_test.json at cb2308fa39a7 (Apache-2.0).
# Source B: Wycheproof pbkdf2_hmacsha512_test.json at cb2308fa39a7 (Apache-2.0).
# Source X: vectors of this project. SHAKE-256 of a label gave each password and salt for P, H,
#   and K. OpenSSL (through Python `cryptography`) and plain Python computed and checked each key.
#   Plain Python skipped K R 4 (N = 1048576, r = 8, p = 1) for speed, and OpenSSL checked it.
#   Records E and Q (parameters that fail) have no outside oracle and follow pbkdf2.vx and scrypt.vx.
# Format: see the doc string of scrypt.py. Bytes are hex, "-" is no bytes."""


def hexs(b):
    return b.hex() or "-"


def shake_pbkdf2(label, n):
    return hashlib.shake_256(("vx_crypto pbkdf2 " + label).encode()).digest(n)


def shake_scrypt(label, n):
    return hashlib.shake_256(("vx_crypto scrypt " + label).encode()).digest(n)


# ------------------------------------------------------------ plain Python ---------------------

def _hmac_states(bits, key):
    """Initial inner and outer SHA-2 hash states of RFC 2104 HMAC."""
    name = HASHES[bits]
    block_size = BLOCK[bits]
    if len(key) > block_size:
        key = hashlib.new(name, key).digest()
    key = key.ljust(block_size, b"\x00")
    inner = hashlib.new(name, bytes(b ^ 0x36 for b in key))
    outer = hashlib.new(name, bytes(b ^ 0x5C for b in key))
    return inner, outer


def plain_hmac(bits, key, msg):
    """HMAC of RFC 2104 over hashlib SHA-2."""
    inner, outer = _hmac_states(bits, key)
    inner.update(msg)
    outer.update(inner.digest())
    return outer.digest()


def plain_pbkdf2(bits, pw, salt, iterations, length):
    """PBKDF2 of RFC 8018 section 5.2 over plain Python HMAC."""
    inner_base, outer_base = _hmac_states(bits, pw)
    h = inner_base.digest_size
    blocks = (length + h - 1) // h
    out = bytearray()
    for i in range(1, blocks + 1):
        ih = inner_base.copy()
        ih.update(salt)
        ih.update(i.to_bytes(4, "big"))
        oh = outer_base.copy()
        oh.update(ih.digest())
        u = oh.digest()
        if iterations == 1:
            out.extend(u)
            continue
        t = int.from_bytes(u, "big")
        for _ in range(iterations - 1):
            ih = inner_base.copy()
            ih.update(u)
            oh = outer_base.copy()
            oh.update(ih.digest())
            u = oh.digest()
            t ^= int.from_bytes(u, "big")
        out.extend(t.to_bytes(h, "big"))
    return bytes(out[:length])


def _salsa20_8_words(w):
    """Salsa20/8 core of RFC 7914 section 3 on 16 32-bit words."""
    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15 = w
    m = 0xFFFFFFFF
    for _ in range(4):
        t = (x0 + x12) & m
        x4 ^= ((t << 7) | (t >> 25)) & m
        t = (x4 + x0) & m
        x8 ^= ((t << 9) | (t >> 23)) & m
        t = (x8 + x4) & m
        x12 ^= ((t << 13) | (t >> 19)) & m
        t = (x12 + x8) & m
        x0 ^= ((t << 18) | (t >> 14)) & m
        t = (x5 + x1) & m
        x9 ^= ((t << 7) | (t >> 25)) & m
        t = (x9 + x5) & m
        x13 ^= ((t << 9) | (t >> 23)) & m
        t = (x13 + x9) & m
        x1 ^= ((t << 13) | (t >> 19)) & m
        t = (x1 + x13) & m
        x5 ^= ((t << 18) | (t >> 14)) & m
        t = (x10 + x6) & m
        x14 ^= ((t << 7) | (t >> 25)) & m
        t = (x14 + x10) & m
        x2 ^= ((t << 9) | (t >> 23)) & m
        t = (x2 + x14) & m
        x6 ^= ((t << 13) | (t >> 19)) & m
        t = (x6 + x2) & m
        x10 ^= ((t << 18) | (t >> 14)) & m
        t = (x15 + x11) & m
        x3 ^= ((t << 7) | (t >> 25)) & m
        t = (x3 + x15) & m
        x7 ^= ((t << 9) | (t >> 23)) & m
        t = (x7 + x3) & m
        x11 ^= ((t << 13) | (t >> 19)) & m
        t = (x11 + x7) & m
        x15 ^= ((t << 18) | (t >> 14)) & m

        t = (x0 + x3) & m
        x1 ^= ((t << 7) | (t >> 25)) & m
        t = (x1 + x0) & m
        x2 ^= ((t << 9) | (t >> 23)) & m
        t = (x2 + x1) & m
        x3 ^= ((t << 13) | (t >> 19)) & m
        t = (x3 + x2) & m
        x0 ^= ((t << 18) | (t >> 14)) & m
        t = (x5 + x4) & m
        x6 ^= ((t << 7) | (t >> 25)) & m
        t = (x6 + x5) & m
        x7 ^= ((t << 9) | (t >> 23)) & m
        t = (x7 + x6) & m
        x4 ^= ((t << 13) | (t >> 19)) & m
        t = (x4 + x7) & m
        x5 ^= ((t << 18) | (t >> 14)) & m
        t = (x10 + x9) & m
        x11 ^= ((t << 7) | (t >> 25)) & m
        t = (x11 + x10) & m
        x8 ^= ((t << 9) | (t >> 23)) & m
        t = (x8 + x11) & m
        x9 ^= ((t << 13) | (t >> 19)) & m
        t = (x9 + x8) & m
        x10 ^= ((t << 18) | (t >> 14)) & m
        t = (x15 + x14) & m
        x12 ^= ((t << 7) | (t >> 25)) & m
        t = (x12 + x15) & m
        x13 ^= ((t << 9) | (t >> 23)) & m
        t = (x13 + x12) & m
        x14 ^= ((t << 13) | (t >> 19)) & m
        t = (x14 + x13) & m
        x15 ^= ((t << 18) | (t >> 14)) & m
    return (
        (x0 + w[0]) & m, (x1 + w[1]) & m, (x2 + w[2]) & m, (x3 + w[3]) & m,
        (x4 + w[4]) & m, (x5 + w[5]) & m, (x6 + w[6]) & m, (x7 + w[7]) & m,
        (x8 + w[8]) & m, (x9 + w[9]) & m, (x10 + w[10]) & m, (x11 + w[11]) & m,
        (x12 + w[12]) & m, (x13 + w[13]) & m, (x14 + w[14]) & m, (x15 + w[15]) & m,
    )


def plain_salsa20_8(block):
    """Salsa20/8 of RFC 7914 section 3 on 64 bytes."""
    assert len(block) == 64
    return struct.pack("<16I", *_salsa20_8_words(struct.unpack("<16I", block)))


def _block_mix_chunks(chunks, r):
    x = chunks[-1]
    even = [None] * r
    odd = [None] * r
    for i in range(r):
        c0 = chunks[2 * i]
        x = _salsa20_8_words([a ^ b for a, b in zip(x, c0)])
        even[i] = x
        c1 = chunks[2 * i + 1]
        x = _salsa20_8_words([a ^ b for a, b in zip(x, c1)])
        odd[i] = x
    return even + odd


def plain_block_mix(b, r):
    """scryptBlockMix of RFC 7914 section 4 on 128 * r bytes."""
    assert len(b) == 128 * r
    words = struct.unpack("<%dI" % (32 * r), b)
    chunks = [words[i * 16:(i + 1) * 16] for i in range(2 * r)]
    mixed = _block_mix_chunks(chunks, r)
    out = []
    for c in mixed:
        out.extend(c)
    return struct.pack("<%dI" % (32 * r), *out)


def _ro_mix_chunks(chunks, r, log_n):
    n = 1 << log_n
    mask = n - 1
    x = chunks
    v = [None] * n
    for i in range(n):
        v[i] = x
        x = _block_mix_chunks(x, r)
    for _ in range(n):
        j = x[-1][0] & mask
        vj = v[j]
        x = [[a ^ b for a, b in zip(xc, vc)] for xc, vc in zip(x, vj)]
        x = _block_mix_chunks(x, r)
    return x


def plain_ro_mix(b, r, log_n):
    """scryptROMix of RFC 7914 section 5 on 128 * r bytes."""
    assert len(b) == 128 * r
    words = struct.unpack("<%dI" % (32 * r), b)
    chunks = [words[i * 16:(i + 1) * 16] for i in range(2 * r)]
    mixed = _ro_mix_chunks(chunks, r, log_n)
    out = []
    for c in mixed:
        out.extend(c)
    return struct.pack("<%dI" % (32 * r), *out)


def plain_scrypt(pw, salt, log_n, r, p, length):
    """scrypt of RFC 7914 section 6 on top of plain Python PBKDF2."""
    b = plain_pbkdf2(256, pw, salt, 1, p * 128 * r)
    words = struct.unpack("<%dI" % (len(b) // 4), b)
    out_words = []
    block_words = 32 * r
    for k in range(p):
        base = k * block_words
        chunks = [words[base + i * 16:base + (i + 1) * 16] for i in range(2 * r)]
        mixed = _ro_mix_chunks(chunks, r, log_n)
        for c in mixed:
            out_words.extend(c)
    b_prime = struct.pack("<%dI" % len(out_words), *out_words)
    return plain_pbkdf2(256, pw, b_prime, 1, length)


# ---------------------------------------------------------------- the oracle -------------------

def openssl_pbkdf2(bits, pw, salt, iterations, length):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    alg = {224: hashes.SHA224, 256: hashes.SHA256, 384: hashes.SHA384, 512: hashes.SHA512}[bits]
    return PBKDF2HMAC(algorithm=alg(), length=length, salt=salt, iterations=iterations).derive(pw)


def openssl_scrypt(pw, salt, log_n, r, p, length):
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

    return Scrypt(salt=salt, length=length, n=1 << log_n, r=r, p=p).derive(pw)


def pbkdf2_both(bits, pw, salt, iterations, length):
    """PBKDF2 key from OpenSSL, checked against plain Python PBKDF2."""
    got = openssl_pbkdf2(bits, pw, salt, iterations, length)
    assert got == plain_pbkdf2(bits, pw, salt, iterations, length), (bits, iterations, length)
    return got


def scrypt_both(pw, salt, log_n, r, p, length):
    """scrypt key from OpenSSL, checked against plain Python scrypt when within PLAIN_SCRYPT_MAX_WORK."""
    got = openssl_scrypt(pw, salt, log_n, r, p, length)
    if r * p * (1 << log_n) <= PLAIN_SCRYPT_MAX_WORK:
        assert got == plain_scrypt(pw, salt, log_n, r, p, length), (log_n, r, p, length)
    return got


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


def p_record(source, number, bits, pw, salt, iterations, key=None, length=None):
    if key is None:
        key = pbkdf2_both(bits, pw, salt, iterations, length)
    else:
        assert pbkdf2_both(bits, pw, salt, iterations, len(key)) == key, (source, number)
    return "P %s %d %d %s %s %d %s" % (source, number, bits, hexs(pw), hexs(salt), iterations, hexs(key))


def k_record(source, number, pw, salt, log_n, r, p, key=None, length=None):
    if key is None:
        key = scrypt_both(pw, salt, log_n, r, p, length)
    else:
        assert scrypt_both(pw, salt, log_n, r, p, len(key)) == key, (source, number)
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
    assert plain_salsa20_8(inp) == outp
    out.append("S 8 %s %s" % (hexs(inp), hexs(outp)))
    # Section 9: r = 1, and the blocks B[0] and B[1] of 64 bytes.
    sec = section(text, "9.  Test Vectors for scryptBlockMix", "10.  Test Vectors for scryptROMix")
    inp, outp = re.search(r"INPUT(.*)OUTPUT(.*)", sec, re.S).groups()
    inp = hex_bytes(re.sub(r"B'?\[\d\]\s*=", "", inp))
    outp = hex_bytes(re.sub(r"B'?\[\d\]\s*=", "", outp))
    assert len(inp) == 128 and len(outp) == 128
    assert plain_block_mix(inp, 1) == outp
    out.append("M 9 1 %s %s" % (hexs(inp), hexs(outp)))
    # Section 10: r = 1 and N = 16.
    sec = section(text, "10.  Test Vectors for scryptROMix", "11.  Test Vectors for PBKDF2")
    inp, outp = re.search(r"INPUT:(.*)OUTPUT:(.*)", sec, re.S).groups()
    inp, outp = hex_bytes(re.sub(r"B =", "", inp)), hex_bytes(re.sub(r"B =", "", outp))
    assert len(inp) == 128 and len(outp) == 128
    assert plain_ro_mix(inp, 1, 4) == outp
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


# ------------------------------------------------------------------ Wycheproof -----------------

def find_wycheproof_file(folder, filename):
    for candidate in (
        os.path.join(folder, filename),
        os.path.join(folder, "testvectors_v1", filename),
    ):
        if os.path.isfile(candidate):
            return candidate
    sys.exit("could not find %s under %s" % (filename, folder))


def wycheproof_records(folder):
    out = []
    for source, bits in (("A", 256), ("B", 512)):
        path = find_wycheproof_file(folder, "pbkdf2_hmacsha%d_test.json" % bits)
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
        # (password length, salt length, iterations, key length)
        specs = [(0, 0, 1, h)]
        # Key lengths around one hash and around two. The first block is T_1, and then T_2.
        for length in (1, h - 1, h, h + 1, 2 * h, 2 * h + 1, 3 * h - 1):
            specs.append((5, 8, 2, length))
        # Passwords around the block of the hash: a key above the block is hashed first.
        for pw_len in (block - 1, block, block + 1, 2 * block):
            specs.append((pw_len, 16, 3, h))
        # 257 blocks: the second byte of the block number is not 0.
        specs.append((9, 3, 1, 257 * h))
        specs.append((9, 3, 100, 70))
        # A salt that is longer than a block, and a salt of 1 byte.
        specs.append((4, block + 3, 2, h))
        specs.append((4, 1, 2, h))
        for pw_len, salt_len, c, length in specs:
            n += 1
            pw = shake_pbkdf2("password %d" % n, pw_len)
            salt = shake_pbkdf2("salt %d" % n, salt_len)
            out.append(p_record("X", n, bits, pw, salt, c, length=length))
    return out


def extra_long_pbkdf2():
    """A key as long as the limit, with 1 round: the block numbers go up to 65536 and above."""
    out = []
    for n, bits in enumerate((256, 224, 512), 1):
        pw = shake_pbkdf2("long password %d" % n, 8)
        salt = shake_pbkdf2("long salt %d" % n, 4)
        key = pbkdf2_both(bits, pw, salt, 1, PBKDF2_MAX_OUTPUT_BYTES)
        out.append("H X %d %d %s %s 1 %d %s" % (n, bits, hexs(pw), hexs(salt), PBKDF2_MAX_OUTPUT_BYTES,
                                                 hashlib.sha256(key).hexdigest()))
    return out


def extra_scrypt():
    out = []
    # (password length, salt length, log_n, r, p, key length)
    specs = [
        (0, 0, 1, 1, 1, 1),
        (1, 1, 1, 1, 1, 32),
        (7, 9, 2, 2, 3, 33),
        (7, 9, 3, 1, 5, 31),
        (20, 5, 4, 3, 2, 100),
        (20, 5, 5, 4, 1, 129),
        (100, 200, 6, 2, 1, 64),
        (9, 5, 8, 8, 2, 40),
        # The most that RFC 7914 section 2 allows for r = 1: N = 2^15 is less than 2^16.
        (5, 2, 15, 1, 1, 32),
        # r = 16 and a big r with a small N.
        (3, 3, 6, 16, 1, 32),
        (3, 3, 3, 30, 1, 17),
        # N = 2^12 with r = 8 and p = 2.
        (1, 1, 12, 8, 2, 64),
        # 128 * r * p > 4 MiB (PBKDF2_MAX_OUTPUT_BYTES): scrypt uses internal PBKDF2 up to 1 GiB.
        (8, 4, 1, 1, 32769, 32),
        (11, 4, 1, 8, 4097, 32),
    ]
    for n, (pw_len, salt_len, log_n, r, p, length) in enumerate(specs, 1):
        pw = shake_scrypt("password %d" % n, pw_len)
        salt = shake_scrypt("salt %d" % n, salt_len)
        out.append(k_record("X", n, pw, salt, log_n, r, p, length=length))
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
    k1 = openssl_scrypt_oracle(pw1, salt1, 1, 1, 1 << 23, 32, 2 * SCRYPT_MAX_MEMORY_BYTES)
    assert scrypt_oracle(pw1, salt1, 1, 1, 1 << 23, 32) == k1
    lines.append("# log_n 1, r 1, p 2^23: block B is 1 GiB, and PBKDF2 block numbers go past 2^24.")
    lines.append("K X 1 %s %s 1 1 %d %s" % (hexs(pw1), hexs(salt1), 1 << 23, hexs(k1)))
    # 2: log_n = 1, r = 2^22, p = 1. The ROMix table is 128 * 2^22 * 2 = 1 GiB.
    # OpenSSL requires maxmem_bytes >= 128 * r * (N + p + 2), which is 2.5 GiB here.
    pw2, salt2 = b"limit-r", b"salt"
    k2 = openssl_scrypt_oracle(pw2, salt2, 1, 1 << 22, 1, 32, 3 * SCRYPT_MAX_MEMORY_BYTES)
    lines.append("# log_n 1, r 2^22, p 1: the ROMix table is 1 GiB.")
    lines.append("K X 2 %s %s 1 %d 1 %s" % (hexs(pw2), hexs(salt2), 1 << 22, hexs(k2)))
    return lines


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--limits":
        print("\n".join(limit_records()))
        return
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    rfc, wycheproof_folder = sys.argv[1:3]
    lines = [HEADER]
    lines += rfc_records(rfc)
    lines += wycheproof_records(wycheproof_folder)
    lines += extra_pbkdf2()
    lines += extra_long_pbkdf2()
    lines += extra_scrypt()
    lines += extra_errors()
    lines += extra_pbkdf2_errors()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
