#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors of HKDF as text records for
tests/frontend/pass/packages/vx_crypto_hkdf.vx.

Usage:
  python3 -I hkdf.py <wycheproof-folder> > hkdf.txt

<wycheproof-folder> is C2SP/wycheproof at commit cb2308fa39a7 (Apache-2.0). The script reads
hkdf_sha256_test.json and hkdf_sha512_test.json in it. The script requires the Python package `cryptography` for OpenSSL.

Each record is one line. Bytes are lowercase hex, and "-" means empty bytes:

  V <source> <number> <hash> <ikm> <salt> <info> <size> <prk> <okm> <result>

The source is:
  R: RFC 5869 Appendix A.1, A.2 and A.3 (SHA-256, cross-checked with Wycheproof)
  A: Wycheproof hkdf_sha256_test.json
  B: Wycheproof hkdf_sha512_test.json
  X: Vectors of this project for SHA-224, SHA-256, SHA-384 and SHA-512

The hash is 224, 256, 384 or 512. <prk> is the expected PRK in hex, or "-" when the source gives
no PRK. <okm> is the expected OKM in hex, or "-" for zero-length or invalid cases. <result> is v
for valid or i for invalid (output size above 255 * HashLen).

For source X, SHAKE-256 of a label gives ikm, salt and info. The script checks every record with
OpenSSL (`HKDF` and `HKDFExpand`) and with a plain Python HKDF on `hashlib`. Any mismatch stops
the script.
"""
import hashlib
import json
import os
import sys

from cryptography.hazmat.primitives import hashes as crypto_hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF as CryptoHKDF
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand as CryptoHKDFExpand

HASH_NAMES = {224: "sha224", 256: "sha256", 384: "sha384", 512: "sha512"}
HASH_LEN = {224: 28, 256: 32, 384: 48, 512: 64}
BLOCK_LEN = {224: 64, 256: 64, 384: 128, 512: 128}
CRYPTO_ALG = {
    224: crypto_hashes.SHA224,
    256: crypto_hashes.SHA256,
    384: crypto_hashes.SHA384,
    512: crypto_hashes.SHA512,
}

HEADER = """# Test vectors for HKDF. packages/vx_crypto/tests/vectors/hkdf.py made this file.
# Source R: RFC 5869 Appendix A.1, A.2 and A.3 (SHA-256). Appendix A.4 to A.7 use SHA-1, which
#   vx_pqc does not have.
# Source A: Wycheproof hkdf_sha256_test.json at commit cb2308fa39a7 (Apache-2.0).
# Source B: Wycheproof hkdf_sha512_test.json at commit cb2308fa39a7 (Apache-2.0).
# Source X: Vectors of this project for SHA-224, SHA-256, SHA-384 and SHA-512. SHAKE-256 of a
#   label gave ikm, salt and info. OpenSSL and plain Python checked each output.
# Format: V <source> <number> <hash> <ikm> <salt> <info> <size> <prk> <okm> <result>.
# Bytes are lowercase hex. "-" means empty bytes (or no PRK). Result v is valid, i is invalid."""


def py_hmac(bits, key, msg):
    """Computes HMAC (RFC 2104 section 2) on top of hashlib SHA-2."""
    block_size = BLOCK_LEN[bits]
    hash_fn = getattr(hashlib, HASH_NAMES[bits])
    if len(key) > block_size:
        key = hash_fn(key).digest()
    key = key + b"\x00" * (block_size - len(key))
    ipad = bytes(b ^ 0x36 for b in key)
    opad = bytes(b ^ 0x5C for b in key)
    inner = hash_fn(ipad + msg).digest()
    return hash_fn(opad + inner).digest()


def py_hkdf_extract(bits, salt, ikm):
    """Computes HKDF-Extract (RFC 5869 section 2.2) with py_hmac."""
    key = salt if len(salt) > 0 else (b"\x00" * HASH_LEN[bits])
    return py_hmac(bits, key, ikm)


def py_hkdf_expand(bits, prk, info, length):
    """Computes HKDF-Expand (RFC 5869 section 2.3) with py_hmac."""
    hlen = HASH_LEN[bits]
    assert 0 <= length <= 255 * hlen
    out = bytearray()
    prev = b""
    counter = 1
    while len(out) < length:
        prev = py_hmac(bits, prk, prev + info + bytes([counter]))
        out.extend(prev)
        counter += 1
    return bytes(out[:length])


def openssl_hkdf(bits, salt, ikm, info, length):
    kdf = CryptoHKDF(
        algorithm=CRYPTO_ALG[bits](),
        length=length,
        salt=salt if len(salt) > 0 else None,
        info=info,
    )
    return kdf.derive(ikm)


def openssl_hkdf_expand(bits, prk, info, length):
    kdf = CryptoHKDFExpand(
        algorithm=CRYPTO_ALG[bits](),
        length=length,
        info=info,
    )
    return kdf.derive(prk)


def assert_openssl_rejects(bits, salt, ikm, prk, info, size):
    """Checks that OpenSSL HKDF and HKDFExpand reject a length above 255 * HashLen."""
    try:
        openssl_hkdf(bits, salt, ikm, info, size)
    except ValueError:
        pass
    else:
        raise AssertionError(("OpenSSL HKDF accepted invalid size", bits, size))
    try:
        openssl_hkdf_expand(bits, prk, info, size)
    except ValueError:
        pass
    else:
        raise AssertionError(("OpenSSL HKDFExpand accepted invalid size", bits, size))


def hexs(b):
    return b.hex() if b else "-"


def shake(label, n):
    return hashlib.shake_256(("vx_crypto hkdf " + label).encode()).digest(n)


def record(source, number, bits, ikm, salt, info, size, prk, okm, result):
    """Formats one vector line after checking it with OpenSSL and plain Python."""
    hlen = HASH_LEN[bits]
    max_len = 255 * hlen
    expected_prk = py_hkdf_extract(bits, salt, ikm)
    if prk is not None:
        assert prk == expected_prk, (source, number, bits, prk.hex(), expected_prk.hex())
    if result == "v":
        assert 0 <= size <= max_len, (source, number, bits, size)
        expected_okm = py_hkdf_expand(bits, expected_prk, info, size)
        assert okm == expected_okm, (source, number, bits)
        assert okm == openssl_hkdf(bits, salt, ikm, info, size), (source, number, bits)
        assert okm == openssl_hkdf_expand(bits, expected_prk, info, size), (source, number, bits)
        if size == 0:
            # Verify expected_prk through OpenSSL even when output length is zero.
            probe = py_hkdf_expand(bits, expected_prk, info, hlen)
            assert openssl_hkdf(bits, salt, ikm, info, hlen) == probe, (source, number, bits)
            assert openssl_hkdf_expand(bits, expected_prk, info, hlen) == probe, (
                source,
                number,
                bits,
            )
    else:
        assert result == "i" and size > max_len, (source, number, bits, size, result)
        assert okm == b"", (source, number, bits, okm)
        assert_openssl_rejects(bits, salt, ikm, expected_prk, info, size)
        probe = py_hkdf_expand(bits, expected_prk, info, hlen)
        assert openssl_hkdf(bits, salt, ikm, info, hlen) == probe, (source, number, bits)
        assert openssl_hkdf_expand(bits, expected_prk, info, hlen) == probe, (source, number, bits)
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
# RFC 5869 Appendix A.1, A.2 and A.3 (SHA-256). Cross-checked below against Wycheproof records
# with the same input.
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


# ---------------------------------------------------------------- Wycheproof ------------------


def find_wycheproof_file(folder, filename):
    for candidate in (
        os.path.join(folder, filename),
        os.path.join(folder, "testvectors_v1", filename),
    ):
        if os.path.isfile(candidate):
            return candidate
    sys.exit(f"Could not find {filename} under {folder}")


def wycheproof_records(folder, name, source, bits):
    path = find_wycheproof_file(folder, name + ".json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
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


# ---------------------------------------------------------------- This project ----------------


def made_records():
    """Vectors of this project for SHA-224, SHA-256, SHA-384 and SHA-512."""
    out = []
    number = 0
    for bits in (224, 256, 384, 512):
        hlen = HASH_LEN[bits]
        blen = BLOCK_LEN[bits]
        cases = [
            # Multi-block output with non-empty salt, ikm and info.
            ("multi", 22, 13, 10, hlen * 2 + 7, "v"),
            # Empty salt and empty info.
            ("empty_salt_info", 32, 0, 0, hlen + 1, "v"),
            # Empty IKM with non-empty salt and info.
            ("empty_ikm", 0, 16, 9, hlen, "v"),
            # Long salt (> block size) and long info (> block size).
            ("long_inputs", blen + 11, blen + 17, blen + 19, hlen - 1, "v"),
            # Zero-length output.
            ("zero_out", 22, 3, 4, 0, "v"),
            # Single-byte output.
            ("one_byte_out", 16, 8, 4, 1, "v"),
        ]
        # Wycheproof covers max and max + 1 for SHA-256 and SHA-512. Cover SHA-224 and SHA-384 here.
        if bits in (224, 384):
            cases.append(("max_out", 4, 2, 3, 255 * hlen, "v"))
            cases.append(("over_max", 4, 2, 4, 255 * hlen + 1, "i"))
        for name, ikm_len, salt_len, info_len, size, res in cases:
            number += 1
            prefix = f"sha{bits} {name}"
            ikm = shake(prefix + " ikm", ikm_len) if ikm_len else b""
            salt = shake(prefix + " salt", salt_len) if salt_len else b""
            info = shake(prefix + " info", info_len) if info_len else b""
            prk = py_hkdf_extract(bits, salt, ikm)
            okm = openssl_hkdf(bits, salt, ikm, info, size) if res == "v" else b""
            out.append((number, bits, ikm, salt, info, size, prk, okm, res))
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    wp_dir = sys.argv[1]

    wp256 = wycheproof_records(wp_dir, "hkdf_sha256_test", "A", 256)
    wp512 = wycheproof_records(wp_dir, "hkdf_sha512_test", "B", 512)

    # Cross-check each RFC 5869 vector against the Wycheproof record with the same input.
    wp_by_input = {
        (bits, ikm, salt, info, size): (num, okm, res)
        for _s, num, bits, ikm, salt, info, size, _prk, okm, res in wp256
    }
    matched_rfc = 0
    for num, bits, ikm, salt, info, size, _prk, okm in RFC5869_VECTORS:
        key = (bits, ikm, salt, info, size)
        if key in wp_by_input:
            wp_id, wp_okm, wp_res = wp_by_input[key]
            assert wp_res == "v" and wp_okm == okm, ("Wycheproof mismatch", num, wp_id)
            matched_rfc += 1
    assert matched_rfc == len(RFC5869_VECTORS), (matched_rfc, len(RFC5869_VECTORS))

    print(HEADER)
    for num, bits, ikm, salt, info, size, prk, okm in RFC5869_VECTORS:
        print(record("R", num, bits, ikm, salt, info, size, prk, okm, "v"))
    for s, num, bits, ikm, salt, info, size, prk, okm, res in wp256:
        print(record(s, num, bits, ikm, salt, info, size, prk, okm, res))
    for s, num, bits, ikm, salt, info, size, prk, okm, res in wp512:
        print(record(s, num, bits, ikm, salt, info, size, prk, okm, res))
    for num, bits, ikm, salt, info, size, prk, okm, res in made_records():
        print(record("X", num, bits, ikm, salt, info, size, prk, okm, res))


if __name__ == "__main__":
    main()
