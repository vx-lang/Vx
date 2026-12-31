#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of HMAC as the text records that
tests/frontend/pass/packages/vx_crypto_hmac.vx reads.

Usage: hmac.py <rfc4231.txt> <go-std folder> <wycheproof folder> > hmac.txt

- rfc4231.txt is RFC 4231, from https://www.rfc-editor.org/rfc/rfc4231.txt. The script reads its
  test cases 1 to 7 (sections 4.2 to 4.8) for HMAC-SHA-224, -256, -384 and -512.
- The Go folder is golang/go at the commit in its COMMIT file (BSD-3-Clause, Copyright The Go
  Authors). The script reads crypto/hmac/hmac_test.go in it. It keeps the vectors of SHA-224,
  SHA-256, SHA-384 and SHA-512, and skips the ones of SHA-1 and MD5, which vx_pqc does not have.
- The Wycheproof folder is the one at commit cb2308fa39a7 (Apache-2.0). The script reads
  hmac_sha256_test.json and hmac_sha512_test.json in it.

Each record is one line. Bytes are hex, and "-" is no bytes:

  V <source> <number> <hash> <key> <message> <tag> <result>

The source is R for RFC 4231, G for Go, A for Wycheproof HMAC-SHA-256, B for Wycheproof
HMAC-SHA-512 and X for a vector that this project added. The hash is 224, 256, 384 or 512. The
result is v when the tag is the start of the right HMAC (a whole tag, or a tag cut short), and i
when it is not.

The script computes each tag again with the HMAC of the Python standard library, which calls
OpenSSL. A vector that disagrees stops the script. So a mistake in the parser, or in a vector,
cannot reach the file. The vectors of RFC 4231 and of Go are also checked against each other.
"""
import hashlib
import json
import os
import re
import sys

# This file is called hmac.py, so Python would find it before the standard library module hmac.
# Take the folder of this file out of the search path first.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _HERE]
import hmac as py_hmac  # noqa: E402

HASHES = {224: "sha224", 256: "sha256", 384: "sha384", 512: "sha512"}
BLOCK = {224: 64, 256: 64, 384: 128, 512: 128}

HEADER = """# Test vectors for HMAC. packages/vx_crypto/tests/vectors/hmac.py made this file.
# Source R: RFC 4231 sections 4.2 to 4.8 (test cases 1 to 7), for SHA-224, SHA-256, SHA-384, SHA-512.
# Source G: golang/go crypto/hmac/hmac_test.go (BSD-3-Clause, Copyright The Go Authors), the vectors
#   of SHA-224, SHA-256, SHA-384 and SHA-512 ("Tests from RFC 4231", "Tests from NIST", and the
#   empty key). Its %d vectors for SHA-1 and MD5 are not here: vx_pqc has no SHA-1 or MD5.
# Source A: Wycheproof hmac_sha256_test.json (Apache-2.0).
# Source B: Wycheproof hmac_sha512_test.json (Apache-2.0).
# Source X: vectors that this project added: key lengths and message lengths around the block
#   size of each hash. The HMAC of the Python standard library (OpenSSL) gave the tags.
# Format: V <source> <number> <hash> <key> <message> <tag> <result>. Bytes are hex, "-" is no
# bytes. The result v means that the tag is the start of the right HMAC. The result i means not."""


def mac(hash_bits, key, msg):
    return py_hmac.new(key, msg, getattr(hashlib, HASHES[hash_bits])).digest()


def hexs(b):
    return b.hex() or "-"


def record(source, number, hash_bits, key, msg, tag, result):
    """One line. It checks the vector with the Python HMAC first."""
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


# ---------------------------------------------------------------- Go --------------------------

BYTES_BRACE = re.compile(r"\[\]byte\{([^}]*)\}\s*,\s*")
BYTES_STRING = re.compile(r"\[\]byte\(((?:\s*\"[^\"]*\"\s*\+?)+)\s*\)\s*,\s*")
STRINGS = re.compile(r"((?:\s*\"[^\"]*\"\s*\+?)+)\s*,\s*")
START = re.compile(r"\s*\{\s*(\w+)\.(New\w*),\s*")
END = re.compile(r"\s*[\w.]+,\s*[\w.]+,\s*\},?")


def go_string(expr):
    return "".join(re.findall(r"\"([^\"]*)\"", expr))


def go_bytes(body, pos):
    m = BYTES_BRACE.match(body, pos)
    if m:
        return bytes(int(x, 16) for x in re.findall(r"0x([0-9a-f]{2})", m.group(1))), m.end()
    m = BYTES_STRING.match(body, pos)
    assert m, body[pos:pos + 80]
    return go_string(m.group(1)).encode(), m.end()


def go_records(text):
    """The Go vectors as (hash, key, message, tag) for SHA-2, and the count of the others."""
    start = text.index("var hmacTests = []hmacTest{") + len("var hmacTests = []hmacTest{")
    body = text[start:text.index("\n}\n\nfunc TestHMAC")]
    body = re.sub(r"(?m)^\s*//.*$", "", body)
    names = {("sha256", "New224"): 224, ("sha256", "New"): 256, ("sha512", "New384"): 384,
             ("sha512", "New"): 512}
    pos = 0
    out = []
    skipped = 0
    while body[pos:].strip():
        m = START.match(body, pos)
        assert m, body[pos:pos + 80]
        which = (m.group(1), m.group(2))
        key, pos = go_bytes(body, m.end())
        msg, pos = go_bytes(body, pos)
        m = STRINGS.match(body, pos)
        assert m, body[pos:pos + 80]
        tag = bytes.fromhex(go_string(m.group(1)))
        m = END.match(body, m.end())
        assert m, body[pos:pos + 80]
        pos = m.end()
        if which in names:
            out.append((names[which], key, msg, tag))
        else:
            assert which[0] in ("sha1", "md5"), which
            skipped += 1
    return out, skipped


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


# ---------------------------------------------------------------- Extra -----------------------

def extra_records():
    """Keys and messages around the block size. The bytes are a fixed pattern."""
    out = []
    number = 0
    for bits in (224, 256, 384, 512):
        b = BLOCK[bits]
        for key_len in (0, 1, b - 1, b, b + 1, 2 * b):
            for msg_len in (0, b - 1, b + 1, 3 * b + 7):
                key = bytes((7 * i + 3) & 255 for i in range(key_len))
                msg = bytes((13 * i + 5) & 255 for i in range(msg_len))
                number += 1
                out.append((number, bits, key, msg, mac(bits, key, msg)))
    return out


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    rfc_text = open(sys.argv[1], encoding="ascii").read()
    go_text = open(sys.argv[2] + "/crypto/hmac/hmac_test.go").read()
    rfc = rfc_records(rfc_text)
    go, skipped = go_records(go_text)
    # The Go test has the cases 1, 2, 3, 4, 6 and 7 of RFC 4231 for SHA-256. They must agree.
    rfc_256 = {(k, m): t for (_n, bits, k, m, t) in rfc if bits == 256}
    agreed = 0
    for bits, key, msg, tag in go:
        if bits == 256 and (key, msg) in rfc_256:
            assert rfc_256[(key, msg)] == tag
            agreed += 1
    assert agreed == 6, agreed
    print(HEADER % skipped)
    for number, bits, key, msg, tag in rfc:
        print(record("R", number, bits, key, msg, tag, "v"))
    for number, (bits, key, msg, tag) in enumerate(go, 1):
        print(record("G", number, bits, key, msg, tag, "v"))
    for source, name, bits in (("A", "hmac_sha256_test", 256), ("B", "hmac_sha512_test", 512)):
        for (s, number, b, key, msg, tag, result) in wycheproof_records(sys.argv[3], name, source, bits):
            print(record(s, number, b, key, msg, tag, result))
    for number, bits, key, msg, tag in extra_records():
        print(record("X", number, bits, key, msg, tag, "v"))


if __name__ == "__main__":
    main()
