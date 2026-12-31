#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of HKDF as the text records that
tests/frontend/pass/packages/vx_crypto_hkdf.vx reads.

Usage:
  python3 -I hkdf.py <upstream-folder> > hkdf.txt
  python3 -I hkdf.py <go-crypto-folder> <wycheproof-folder> > hkdf.txt

- The Go folder is golang.org/x/crypto at commit 9fdfd382df7f (BSD-3-Clause, Copyright The Go
  Authors). The script reads hkdf/hkdf_test.go in it. It keeps the 4 SHA-256 vectors (which
  include RFC 5869 Appendix A.1, A.2 and A.3), and skips the 4 SHA-1 vectors, because vx_pqc has
  no SHA-1.
- The Wycheproof folder is C2SP/wycheproof at commit cb2308fa39a7 (Apache-2.0). The script reads
  hkdf_sha256_test.json and hkdf_sha512_test.json in it.

Each record is one line. Bytes are lowercase hex, and "-" is no bytes:

  V <source> <number> <hash> <ikm> <salt> <info> <size> <prk> <okm> <result>

The source is:
  R: RFC 5869 Appendix A.1, A.2 and A.3 (SHA-256, cross-checked with Go and Wycheproof)
  G: golang.org/x/crypto/hkdf/hkdf_test.go (SHA-256 vectors)
  A: Wycheproof hkdf_sha256_test.json
  B: Wycheproof hkdf_sha512_test.json
  X: Extra vectors for SHA-224, SHA-256, SHA-384 and SHA-512, computed with OpenSSL

The hash is 224, 256, 384 or 512. <prk> is the expected PRK in hex or "-" when the source gives
no PRK. <okm> is the expected OKM in hex or "-" for zero-length or invalid cases. <result> is v
for valid or i for invalid (output size above 255 * HashLen).

The script verifies every vector with OpenSSL (through `cryptography.hazmat.primitives.kdf.hkdf`
when available, or `openssl kdf`) and cross-checks with RFC 5869 implemented on Python's `hmac`
and `hashlib`. Any disagreement stops the script.
"""
import hashlib
import hmac as py_hmac
import json
import os
import re
import subprocess
import sys

HASH_NAMES = {224: "sha224", 256: "sha256", 384: "sha384", 512: "sha512"}
HASH_LEN = {224: 28, 256: 32, 384: 48, 512: 64}
BLOCK_LEN = {224: 64, 256: 64, 384: 128, 512: 128}
OPENSSL_DIGEST = {224: "SHA224", 256: "SHA256", 384: "SHA384", 512: "SHA512"}

try:
    from cryptography.hazmat.primitives import hashes as crypto_hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF as CryptoHKDF
    CRYPTO_ALG = {
        224: crypto_hashes.SHA224,
        256: crypto_hashes.SHA256,
        384: crypto_hashes.SHA384,
        512: crypto_hashes.SHA512,
    }
except ImportError:
    CryptoHKDF = None
    CRYPTO_ALG = {}

HEADER = """# Test vectors for HKDF. packages/vx_crypto/tests/vectors/hkdf.py made this file.
# Source R: RFC 5869 Appendix A.1, A.2 and A.3 (SHA-256). Appendix A.4 to A.7 use SHA-1, which
#   vx_pqc does not have.
# Source G: golang.org/x/crypto at commit 9fdfd382df7f, hkdf/hkdf_test.go (BSD-3-Clause,
#   Copyright The Go Authors), the 4 SHA-256 vectors. Its %d SHA-1 vectors are not here: vx_pqc
#   has no SHA-1.
# Source A: Wycheproof hkdf_sha256_test.json at commit cb2308fa39a7 (Apache-2.0).
# Source B: Wycheproof hkdf_sha512_test.json at commit cb2308fa39a7 (Apache-2.0).
# Source X: Extra vectors for SHA-224, SHA-256, SHA-384 and SHA-512 (empty IKM, empty salt, long
#   salt, block boundaries, zero length and 255-block limit), computed with OpenSSL.
# Format: V <source> <number> <hash> <ikm> <salt> <info> <size> <prk> <okm> <result>.
# Bytes are lowercase hex, "-" is no bytes (or no PRK field). Result v is valid, i is invalid."""


def ref_extract(bits, salt, ikm):
    key = salt if len(salt) > 0 else (b"\x00" * HASH_LEN[bits])
    return py_hmac.new(key, ikm, getattr(hashlib, HASH_NAMES[bits])).digest()


def ref_expand(bits, prk, info, length):
    hlen = HASH_LEN[bits]
    assert 0 <= length <= 255 * hlen
    out = bytearray()
    prev = b""
    counter = 1
    while len(out) < length:
        prev = py_hmac.new(
            prk, prev + info + bytes([counter]), getattr(hashlib, HASH_NAMES[bits])
        ).digest()
        out.extend(prev)
        counter += 1
    return bytes(out[:length])


def openssl_hkdf(bits, salt, ikm, info, length):
    if length == 0:
        return b""
    if CryptoHKDF is not None:
        kdf = CryptoHKDF(
            algorithm=CRYPTO_ALG[bits](),
            length=length,
            salt=salt if len(salt) > 0 else None,
            info=info,
        )
        return kdf.derive(ikm)
    cmd = [
        "openssl",
        "kdf",
        "-binary",
        "-keylen",
        str(length),
        "-kdfopt",
        "digest:" + OPENSSL_DIGEST[bits],
    ]
    if len(ikm) > 0:
        cmd.extend(["-kdfopt", "hexkey:" + ikm.hex()])
    else:
        cmd.extend(["-kdfopt", "key:"])
    if len(salt) > 0:
        cmd.extend(["-kdfopt", "hexsalt:" + salt.hex()])
    if len(info) > 0:
        cmd.extend(["-kdfopt", "hexinfo:" + info.hex()])
    cmd.append("HKDF")
    return subprocess.check_output(cmd)


def hexs(b):
    return b.hex() if b else "-"


def record(source, number, bits, ikm, salt, info, size, prk, okm, result):
    """Formats one vector line after checking it against OpenSSL and Python HMAC."""
    max_len = 255 * HASH_LEN[bits]
    expected_prk = ref_extract(bits, salt, ikm)
    if prk is not None:
        assert prk == expected_prk, (source, number, bits, prk.hex(), expected_prk.hex())
    if result == "v":
        assert 0 <= size <= max_len, (source, number, bits, size)
        expected_okm = ref_expand(bits, expected_prk, info, size)
        assert okm == expected_okm, (source, number, bits)
        ossl_okm = openssl_hkdf(bits, salt, ikm, info, size)
        assert okm == ossl_okm, (source, number, bits)
    else:
        assert result == "i" and size > max_len, (source, number, bits, size, result)
        assert okm == b"", (source, number, bits, okm)
    prk_str = hexs(prk) if prk is not None else "-"
    return "V %s %d %d %s %s %s %d %s %s %s" % (
        source,
        number,
        bits,
        hexs(ikm),
        hexs(salt),
        hexs(info),
        size,
        prk_str,
        hexs(okm),
        result,
    )


# ---------------------------------------------------------------- RFC 5869 --------------------
# RFC 5869 Appendix A.1, A.2 and A.3 (SHA-256). Cross-checked below against Go and Wycheproof.
RFC5869_VECTORS = [
    (
        1,
        256,
        bytes.fromhex("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"),
        bytes.fromhex("000102030405060708090a0b0c"),
        bytes.fromhex("f0f1f2f3f4f5f6f7f8f9"),
        42,
        bytes.fromhex("077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"),
        bytes.fromhex(
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
            "34007208d5b887185865"
        ),
    ),
    (
        2,
        256,
        bytes(range(0x00, 0x50)),
        bytes(range(0x60, 0xB0)),
        bytes(range(0xB0, 0x100)),
        82,
        bytes.fromhex("06a6b88c5853361a06104c9ceb35b45cef760014904671014a193f40c15fc244"),
        bytes.fromhex(
            "b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c"
            "59045a99cac7827271cb41c65e590e09da3275600c2f09b8367793a9aca3db71"
            "cc30c58179ec3e87c14c01d5c1f3434f1d87"
        ),
    ),
    (
        3,
        256,
        bytes.fromhex("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"),
        b"",
        b"",
        42,
        bytes.fromhex("19ef24a32c717b167f33a91d6f648bdf96596776afdb6377ac434c1c293ccb04"),
        bytes.fromhex(
            "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d"
            "9d201395faa4b61a96c8"
        ),
    ),
]


# ---------------------------------------------------------------- Go --------------------------

BYTES_BRACE = re.compile(r"\s*\[\]byte\{([^}]*)\}\s*,")
NIL_BYTES = re.compile(r"\s*nil\s*,")
ENTRY_START = re.compile(r"\s*\{\s*(\w+)\.New\s*,")
ENTRY_END = re.compile(r"\s*\}\s*,?")


def parse_go_bytes(body, pos):
    m = NIL_BYTES.match(body, pos)
    if m:
        return b"", m.end()
    m = BYTES_BRACE.match(body, pos)
    assert m, body[pos:pos + 80]
    vals = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", m.group(1))]
    return bytes(vals), m.end()


def go_records(text):
    start = text.index("var hkdfTests = []hkdfTest{") + len("var hkdfTests = []hkdfTest{")
    body = text[start:text.index("\n}\n\nfunc TestHKDF")]
    body = re.sub(r"(?m)^\s*//.*$", "", body)
    pos = 0
    out = []
    skipped = 0
    while body[pos:].strip():
        m = ENTRY_START.match(body, pos)
        assert m, body[pos:pos + 80]
        pkg = m.group(1)
        pos = m.end()
        master, pos = parse_go_bytes(body, pos)
        salt, pos = parse_go_bytes(body, pos)
        prk, pos = parse_go_bytes(body, pos)
        info, pos = parse_go_bytes(body, pos)
        okm, pos = parse_go_bytes(body, pos)
        m = ENTRY_END.match(body, pos)
        assert m, body[pos:pos + 80]
        pos = m.end()
        if pkg == "sha256":
            out.append((256, master, salt, info, len(okm), prk, okm))
        else:
            assert pkg == "sha1", pkg
            skipped += 1
    assert len(out) == 4 and skipped == 4, (len(out), skipped)
    return out, skipped


# ---------------------------------------------------------------- Wycheproof ------------------

def wycheproof_records(folder, name, source, bits):
    data = json.load(open(os.path.join(folder, name + ".json")))
    assert data["algorithm"] == "HKDF-SHA-%d" % bits, data["algorithm"]
    out = []
    for group in data["testGroups"]:
        for t in group["tests"]:
            assert t["result"] in ("valid", "invalid"), t
            res = "v" if t["result"] == "valid" else "i"
            out.append(
                (
                    source,
                    t["tcId"],
                    bits,
                    bytes.fromhex(t["ikm"]),
                    bytes.fromhex(t["salt"]),
                    bytes.fromhex(t["info"]),
                    t["size"],
                    None,
                    bytes.fromhex(t["okm"]),
                    res,
                )
            )
    assert len(out) == data["numberOfTests"], (len(out), data["numberOfTests"])
    return out


# ---------------------------------------------------------------- Extra -----------------------

def extra_records():
    """Vectors for SHA-224, SHA-256, SHA-384 and SHA-512 covering edge cases and limits."""
    out = []
    number = 0
    for bits in (224, 256, 384, 512):
        hlen = HASH_LEN[bits]
        blen = BLOCK_LEN[bits]
        cases = [
            # Multi-block output with non-empty salt, ikm and info.
            (
                bytes((7 * i + 1) & 255 for i in range(22)),
                bytes((11 * i + 3) & 255 for i in range(13)),
                bytes((17 * i + 5) & 255 for i in range(10)),
                hlen * 2 + 7,
                "v",
            ),
            # Empty salt and empty info.
            (
                bytes((3 * i + 9) & 255 for i in range(32)),
                b"",
                b"",
                hlen + 1,
                "v",
            ),
            # Empty IKM with non-empty salt and info.
            (
                b"",
                bytes((5 * i + 2) & 255 for i in range(16)),
                b"empty-ikm",
                hlen,
                "v",
            ),
            # Long salt (> block size) and long info (> block size).
            (
                bytes((13 * i + 7) & 255 for i in range(blen + 11)),
                bytes((19 * i + 4) & 255 for i in range(blen + 17)),
                bytes((23 * i + 6) & 255 for i in range(blen + 19)),
                hlen - 1,
                "v",
            ),
            # Zero-length output.
            (
                b"\x0b" * 22,
                b"\x01\x02\x03",
                b"zero",
                0,
                "v",
            ),
            # Single-byte output.
            (
                b"\xaa" * 16,
                b"\xbb" * 8,
                b"\xcc" * 4,
                1,
                "v",
            ),
        ]
        # Wycheproof covers max and max + 1 for SHA-256 and SHA-512. Cover SHA-224 and SHA-384 here.
        if bits in (224, 384):
            cases.append((b"\x00\x01\x02\x03", b"\x10\x11", b"max", 255 * hlen, "v"))
            cases.append((b"\x00\x01\x02\x03", b"\x10\x11", b"over", 255 * hlen + 1, "i"))
        for ikm, salt, info, size, res in cases:
            number += 1
            prk = ref_extract(bits, salt, ikm)
            okm = openssl_hkdf(bits, salt, ikm, info, size) if res == "v" else b""
            out.append((number, bits, ikm, salt, info, size, prk, okm, res))
    return out


def main():
    if len(sys.argv) == 2:
        go_dir = os.path.join(sys.argv[1], "go-crypto")
        wp_dir = os.path.join(sys.argv[1], "wycheproof")
    elif len(sys.argv) == 3:
        go_dir = sys.argv[1]
        wp_dir = sys.argv[2]
    else:
        sys.exit(__doc__)

    go_text = open(os.path.join(go_dir, "hkdf", "hkdf_test.go")).read()
    go, skipped = go_records(go_text)
    wp256 = wycheproof_records(wp_dir, "hkdf_sha256_test", "A", 256)
    wp512 = wycheproof_records(wp_dir, "hkdf_sha512_test", "B", 512)

    # Cross-check RFC 5869 A.1, A.2, A.3 against Go's first 3 entries and Wycheproof tcId 1, 3, 2.
    wp_by_id = {rec[1]: rec for rec in wp256}
    for idx, (num, bits, ikm, salt, info, size, prk, okm) in enumerate(RFC5869_VECTORS):
        g = go[idx]
        assert g == (bits, ikm, salt, info, size, prk, okm), ("Go mismatch", num)
    for rfc_idx, wp_id in ((0, 1), (1, 3), (2, 2)):
        num, bits, ikm, salt, info, size, _prk, okm = RFC5869_VECTORS[rfc_idx]
        w = wp_by_id[wp_id]
        assert (w[2], w[3], w[4], w[5], w[6], w[8], w[9]) == (
            bits, ikm, salt, info, size, okm, "v"
        ), ("Wycheproof mismatch", num, wp_id)

    print(HEADER % skipped)
    for num, bits, ikm, salt, info, size, prk, okm in RFC5869_VECTORS:
        print(record("R", num, bits, ikm, salt, info, size, prk, okm, "v"))
    for num, (bits, ikm, salt, info, size, prk, okm) in enumerate(go, 1):
        print(record("G", num, bits, ikm, salt, info, size, prk, okm, "v"))
    for s, num, bits, ikm, salt, info, size, prk, okm, res in wp256:
        print(record(s, num, bits, ikm, salt, info, size, prk, okm, res))
    for s, num, bits, ikm, salt, info, size, prk, okm, res in wp512:
        print(record(s, num, bits, ikm, salt, info, size, prk, okm, res))
    for num, bits, ikm, salt, info, size, prk, okm, res in extra_records():
        print(record("X", num, bits, ikm, salt, info, size, prk, okm, res))


if __name__ == "__main__":
    main()
