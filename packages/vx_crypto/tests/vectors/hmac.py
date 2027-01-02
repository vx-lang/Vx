#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of HMAC as the text records that
tests/frontend/pass/packages/vx_crypto_hmac.vx reads.

Usage: python3 -I hmac.py <rfc4231.txt> <wycheproof folder> > hmac.txt

- rfc4231.txt is RFC 4231, from https://www.rfc-editor.org/rfc/rfc4231.txt. The script reads its
  test cases 1 to 7 (sections 4.2 to 4.8) for HMAC-SHA-224, -256, -384 and -512.
- The Wycheproof folder is the one at commit cb2308fa39a7 (Apache-2.0). The script reads
  hmac_sha256_test.json and hmac_sha512_test.json in it.

The script needs the Python package `cryptography`, which computes HMAC with OpenSSL.

Each record is one line. Bytes are hex, and "-" is no bytes:

  V <source> <number> <hash> <key> <message> <tag> <result>

The source is R for RFC 4231, A for Wycheproof HMAC-SHA-256, B for Wycheproof HMAC-SHA-512 and X
for a vector of this project. The hash is 224, 256, 384 or 512. The result is v when the tag is
the start of the right HMAC (a whole tag, or a tag cut short), and i when it is not.

SHAKE-256 of a label gives the key and the message of each vector of this project. The keys and
the messages have lengths on each side of the block size of the hash, and of the last length
that fits in one padded block.

The script computes each tag with OpenSSL and with the plain HMAC below, which uses only the
SHA-2 of hashlib. It stops when the two differ, or when a vector disagrees with them. So a mistake
in the parser or in a vector cannot reach the file.
"""
import hashlib
import json
import os
import re
import sys

# This file is called hmac.py, so without -I Python would find it before the standard library
# module hmac, which other modules can import. Take the folder of this file out of the search path.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
from cryptography.hazmat.primitives import hashes  # noqa: E402
from cryptography.hazmat.primitives import hmac as openssl_hmac  # noqa: E402

HASHES = {224: "sha224", 256: "sha256", 384: "sha384", 512: "sha512"}
OPENSSL_HASHES = {224: hashes.SHA224, 256: hashes.SHA256, 384: hashes.SHA384, 512: hashes.SHA512}
BLOCK = {224: 64, 256: 64, 384: 128, 512: 128}
# The bytes that SHA-2 adds after the message in the last block: 0x80 and the length in 8 bytes
# (SHA-224, SHA-256) or 16 bytes (SHA-384, SHA-512).
PADDING = {224: 9, 256: 9, 384: 17, 512: 17}

HEADER = """# Test vectors for HMAC. packages/vx_crypto/tests/vectors/hmac.py made this file.
# Source R: RFC 4231 sections 4.2 to 4.8 (test cases 1 to 7), for SHA-224, SHA-256, SHA-384, SHA-512.
# Source A: Wycheproof hmac_sha256_test.json at cb2308fa39a7 (Apache-2.0).
# Source B: Wycheproof hmac_sha512_test.json at cb2308fa39a7 (Apache-2.0).
# Source X: vectors of this project. SHAKE-256 gave the keys and the messages, and OpenSSL gave
#   the tags. The lengths are on each side of the block size of each hash.
# Format: V <source> <number> <hash> <key> <message> <tag> <result>. Bytes are hex, "-" is no
# bytes. The result v means that the tag is the start of the right HMAC. The result i means not."""


def plain_mac(hash_bits, key, msg):
    """HMAC as RFC 2104 says it, on top of the SHA-2 of hashlib."""
    block = BLOCK[hash_bits]
    if len(key) > block:
        key = hashlib.new(HASHES[hash_bits], key).digest()
    key = key + bytes(block - len(key))
    inner = hashlib.new(HASHES[hash_bits], bytes(b ^ 0x36 for b in key) + msg).digest()
    return hashlib.new(HASHES[hash_bits], bytes(b ^ 0x5C for b in key) + inner).digest()


def openssl_mac(hash_bits, key, msg):
    h = openssl_hmac.HMAC(key, OPENSSL_HASHES[hash_bits]())
    h.update(msg)
    return h.finalize()


def mac(hash_bits, key, msg):
    """The HMAC from OpenSSL. The plain HMAC must give the same tag."""
    tag = openssl_mac(hash_bits, key, msg)
    assert plain_mac(hash_bits, key, msg) == tag, (hash_bits, key.hex(), msg.hex())
    return tag


def shake(label, n):
    return hashlib.shake_256(("vx_crypto hmac " + label).encode()).digest(n)


def hexs(b):
    return b.hex() or "-"


def record(source, number, hash_bits, key, msg, tag, result):
    """One line. It checks the vector with OpenSSL and the plain HMAC first."""
    right = mac(hash_bits, key, msg)
    is_prefix = right[:len(tag)] == tag and 0 < len(tag) <= len(right)
    assert is_prefix == (result == "v"), (source, number, hash_bits, tag.hex(), right.hex())
    return "V %s %d %d %s %s %s %s" % (source, number, hash_bits, hexs(key), hexs(msg), hexs(tag), result)


# ---------------------------------------------------------------- RFC 4231 --------------------

def rfc_hex(lines):
    """The hex of the lines of one field of RFC 4231: no comment in parentheses, and no spaces."""
    out = ""
    for ln in lines:
        ln = re.sub(r"\([^)]*\)", "", ln)
        out += "".join(re.findall(r"[0-9a-f]+", ln))
    return out


def rfc_cases(text):
    """The cases of section 4 as {number: {"Key": hex, "Data": hex, 224: hex, ...}}."""
    body = text[text.rindex("4.2.  Test Case 1"):text.rindex("5.  Security Considerations")]
    # Remove the page breaks.
    lines = []
    for ln in body.split("\n"):
        if ln.startswith("Nystrom") or ln.startswith("RFC 4231") or ln.startswith("\f"):
            continue
        lines.append(ln.rstrip())
    cases = {}
    case = None
    field = None
    for ln in lines:
        m = re.match(r"4\.\d+\.\s+Test Case (\d)", ln)
        if m:
            case = cases.setdefault(int(m.group(1)), {})
            field = None
            continue
        m = re.match(r"\s+(Key|Data|HMAC-SHA-(224|256|384|512))\s*=?\s*(.*)$", ln)
        if m and case is not None:
            field = m.group(1) if m.group(2) is None else int(m.group(2))
            case[field] = [m.group(3)]
        elif field is not None and re.match(r"\s{10,}[0-9a-f]+", ln):
            case[field].append(ln)
        elif ln.strip() == "":
            continue
        else:
            field = None
    out = {}
    for n, fields in cases.items():
        out[n] = {k: rfc_hex(v) for k, v in fields.items()}
    return out


def rfc_records(text):
    cases = rfc_cases(text)
    assert sorted(cases) == [1, 2, 3, 4, 5, 6, 7], sorted(cases)
    out = []
    number = 0
    for n in sorted(cases):
        c = cases[n]
        for bits in (224, 256, 384, 512):
            tag = c[bits]
            # Test case 5 gives the first 128 bits of the HMAC. The others give all of it.
            assert len(tag) // 2 == (16 if n == 5 else bits // 8), (n, bits, len(tag))
            number += 1
            out.append((number, bits, bytes.fromhex(c["Key"]), bytes.fromhex(c["Data"]), bytes.fromhex(tag)))
    return out


# ---------------------------------------------------------------- Wycheproof ------------------

def wycheproof_records(folder, name, source, bits):
    data = json.load(open("%s/%s.json" % (folder, name)))
    assert data["algorithm"] == "HMACSHA%d" % bits, data["algorithm"]
    out = []
    for group in data["testGroups"]:
        for t in group["tests"]:
            assert t["result"] in ("valid", "invalid"), t
            out.append((source, t["tcId"], bits, bytes.fromhex(t["key"]), bytes.fromhex(t["msg"]),
                        bytes.fromhex(t["tag"]), "v" if t["result"] == "valid" else "i"))
    assert len(out) == data["numberOfTests"], (len(out), data["numberOfTests"])
    return out


# ---------------------------------------------------------------- This project ----------------

def project_records():
    """Keys and messages with lengths on each side of the edges of each hash.

    A key longer than the block is hashed first. The inner hash reads the key block and then the
    message. A message of (block - padding) bytes is the longest that ends in one padded block,
    and one more byte needs another block.
    """
    out = []
    number = 0
    for bits in (224, 256, 384, 512):
        b = BLOCK[bits]
        fits = b - PADDING[bits]
        for key_len in (0, 1, b - 1, b, b + 1, 2 * b):
            for msg_len in (0, 1, fits, fits + 1, b - 1, b, b + 1, 3 * b + 7):
                number += 1
                key = shake("key %d" % number, key_len)
                msg = shake("message %d" % number, msg_len)
                out.append((number, bits, key, msg, mac(bits, key, msg)))
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    rfc_text = open(sys.argv[1], encoding="ascii").read()
    rfc = rfc_records(rfc_text)
    print(HEADER)
    for number, bits, key, msg, tag in rfc:
        print(record("R", number, bits, key, msg, tag, "v"))
    for source, name, bits in (("A", "hmac_sha256_test", 256), ("B", "hmac_sha512_test", 512)):
        for (s, number, b, key, msg, tag, result) in wycheproof_records(sys.argv[2], name, source, bits):
            print(record(s, number, b, key, msg, tag, result))
    for number, bits, key, msg, tag in project_records():
        print(record("X", number, bits, key, msg, tag, "v"))


if __name__ == "__main__":
    main()
