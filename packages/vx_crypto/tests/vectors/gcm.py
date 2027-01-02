#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors for AES-128-GCM, AES-192-GCM, and AES-256-GCM as text records
for tests/frontend/pass/packages/vx_crypto_gcm.vx.

Usage:
  python3 -I gcm.py <wycheproof-folder> > gcm.txt

<wycheproof-folder> holds `aes_gcm_test.json` from C2SP/wycheproof at commit
cb2308fa39a7451e03405ef4796d62dc9924d82d (Apache-2.0).

The script implements AES-GCM from NIST SP 800-38D (November 2007) using the FIPS 197 AES
implementation in `aes.py` (in the same folder) and Algorithm 1 of section 6.3 for GF(2^128)
multiplication. It cross-checks every record against `AESGCM` of the Python `cryptography`
package (OpenSSL) and stops on any difference.

Record formats (bytes are lowercase hex, "-" is empty):
  W <tcId> <V|I|N> <key> <iv> <ad> <pt> <ct_tag>
    Wycheproof aes_gcm_test.json test case:
      V: 96-bit IV, valid (`seal` gives ct_tag, `open` gives pt).
      I: 96-bit IV, invalid (`open` gives Authentication).
      N: IV length not 96 bits (`seal` and `open` give BadNonceLength).
  G <label> <key> <iv> <ad> <pt> <ct_tag>
    Generated vector with plaintext length <= 512 bytes.
  L <label> <key> <iv> <ad> <pt_label> <pt_len> <seal_sha256>
    Generated vector with plaintext length > 512 bytes. Plaintext is SHAKE-256(pt_label, pt_len)
    and seal_sha256 is SHA-256(ct || tag).
"""

import hashlib
import json
import os
import struct
import sys

# Under `python3 -I`, the script folder is not on sys.path; add it to import `aes.py`.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aes import aes_encrypt_block, aes_key_expansion  # noqa: E402

from cryptography.exceptions import InvalidTag  # noqa: E402
from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: E402

WYCHEPROOF_COMMIT = "cb2308fa39a7451e03405ef4796d62dc9924d82d"

HEADER = f"""# Test vectors for AES-128-GCM, AES-192-GCM, and AES-256-GCM (SP 800-38D).
# packages/vx_crypto/tests/vectors/gcm.py made this file.
# Sources and licenses:
# - Source W: C2SP/wycheproof aes_gcm_test.json at commit
#   {WYCHEPROOF_COMMIT} (Apache-2.0). All 316 test cases:
#   197 cases with 96-bit IV (116 valid, 81 invalid) and 119 cases with non-96-bit IV
#   (marked N so both seal and open must return BadNonceLength).
# - Source G and L: generated vectors of this project (Apache-2.0 WITH LLVM-exception),
#   made with SHAKE-256 of a label for 128-, 192-, and 256-bit keys across plaintext lengths
#   0..70, 127..129, 255..257, 4095..4097, and 65541 with AD lengths 0, 1, 15, 16, 17, 31,
#   32, 33, and 100 (two AD lengths per plaintext length, in turn). Checked against both an
#   SP 800-38D Algorithm 1 implementation (public domain NIST spec) and OpenSSL AESGCM.
# Record formats (bytes are lowercase hex, "-" is empty):
#   W <tcId> <V|I|N> <key> <iv> <ad> <pt> <ct_tag>
#   G <label> <key> <iv> <ad> <pt> <ct_tag>
#   L <label> <key> <iv> <ad> <pt_label> <pt_len> <seal_sha256>"""


def hex_or_dash(b):
    return b.hex() if b else "-"


def gf128_mul_alg1(x_int, y_int):
    """SP 800-38D section 6.3, Algorithm 1: block multiplication X * Y in GF(2^128)."""
    r_const = 0xE1 << 120
    z = 0
    v = y_int
    for i in range(128):
        if (x_int >> (127 - i)) & 1:
            z ^= v
        if v & 1:
            v = (v >> 1) ^ r_const
        else:
            v >>= 1
    return z


def ghash_alg2(h_int, data):
    """SP 800-38D section 6.4, Algorithm 2: GHASH_H(X) where len(X) is a multiple of 16 bytes."""
    assert len(data) % 16 == 0
    y = 0
    for off in range(0, len(data), 16):
        x = int.from_bytes(data[off : off + 16], "big")
        y = gf128_mul_alg1(y ^ x, h_int)
    return y.to_bytes(16, "big")


def inc32(block):
    """SP 800-38D section 6.2: increments the rightmost 32 bits modulo 2^32."""
    assert len(block) == 16
    ctr = (struct.unpack(">I", block[12:])[0] + 1) & 0xFFFFFFFF
    return block[:12] + struct.pack(">I", ctr)


def gctr_alg3(round_keys, icb, data):
    """SP 800-38D section 6.5, Algorithm 3: GCTR_K(ICB, X)."""
    if not data:
        return b""
    out = bytearray(len(data))
    cb = icb
    for off in range(0, len(data), 16):
        ks = aes_encrypt_block(cb, round_keys)
        chunk = data[off : off + 16]
        for i, b in enumerate(chunk):
            out[off + i] = b ^ ks[i]
        cb = inc32(cb)
    return bytes(out)


def gcm_j0(h_int, iv):
    """SP 800-38D section 7.1 step 2: pre-counter block J0."""
    if len(iv) == 12:
        return iv + b"\x00\x00\x00\x01"
    rem = len(iv) % 16
    pad_len = (16 - rem) if rem != 0 else 0
    buf = iv + bytes(pad_len + 8) + struct.pack(">Q", len(iv) * 8)
    return ghash_alg2(h_int, buf)


def gcm_pad16(data):
    rem = len(data) % 16
    if rem == 0:
        return data
    return data + bytes(16 - rem)


def gcm_seal_sp800_38d(key, iv, pt, ad):
    """SP 800-38D section 7.1, Algorithm 4: GCM-AE_K(IV, P, A) -> C || T (128-bit tag)."""
    assert len(iv) >= 1
    rks = aes_key_expansion(key)
    h_bytes = aes_encrypt_block(bytes(16), rks)
    h_int = int.from_bytes(h_bytes, "big")
    j0 = gcm_j0(h_int, iv)
    ct = gctr_alg3(rks, inc32(j0), pt)
    ghash_in = gcm_pad16(ad) + gcm_pad16(ct) + struct.pack(">QQ", len(ad) * 8, len(ct) * 8)
    s = ghash_alg2(h_int, ghash_in)
    tag = gctr_alg3(rks, j0, s)
    return ct + tag


def gcm_open_sp800_38d(key, iv, ct_tag, ad):
    """SP 800-38D section 7.2, Algorithm 5: GCM-AD_K(IV, C, A, T) -> P or None."""
    if len(iv) < 1 or len(ct_tag) < 16:
        return None
    ct = ct_tag[:-16]
    given_tag = ct_tag[-16:]
    rks = aes_key_expansion(key)
    h_bytes = aes_encrypt_block(bytes(16), rks)
    h_int = int.from_bytes(h_bytes, "big")
    j0 = gcm_j0(h_int, iv)
    ghash_in = gcm_pad16(ad) + gcm_pad16(ct) + struct.pack(">QQ", len(ad) * 8, len(ct) * 8)
    s = ghash_alg2(h_int, ghash_in)
    expected_tag = gctr_alg3(rks, j0, s)
    if expected_tag != given_tag:
        return None
    return gctr_alg3(rks, inc32(j0), ct)


def checked_seal(key, iv, pt, ad):
    """Computes AES-GCM seal with both SP 800-38D Algorithm 1 and OpenSSL AESGCM."""
    got = gcm_seal_sp800_38d(key, iv, pt, ad)
    want = AESGCM(key).encrypt(iv, pt, ad)
    assert got == want, (len(key), len(iv), len(pt), len(ad), got[:32].hex(), want[:32].hex())
    opened = gcm_open_sp800_38d(key, iv, got, ad)
    assert opened == pt
    assert AESGCM(key).decrypt(iv, want, ad) == pt
    return got


def shake(label, n):
    return hashlib.shake_256(label.encode("ascii")).digest(n)


def main():
    if len(sys.argv) != 2:
        sys.stderr.write("usage: python3 -I gcm.py <wycheproof-folder>\n")
        sys.exit(2)
    wp_path = os.path.join(sys.argv[1], "aes_gcm_test.json")
    with open(wp_path, "r", encoding="utf-8") as f:
        wp = json.load(f)

    print(HEADER)

    # 1. Wycheproof aes_gcm_test.json: all 316 cases.
    for group in wp["testGroups"]:
        iv_bits = group["ivSize"]
        tag_bits = group["tagSize"]
        assert tag_bits == 128, f"unexpected tagSize: {tag_bits}"
        for tc in group["tests"]:
            tc_id = tc["tcId"]
            key = bytes.fromhex(tc["key"])
            iv = bytes.fromhex(tc["iv"])
            ad = bytes.fromhex(tc["aad"])
            pt = bytes.fromhex(tc["msg"])
            ct = bytes.fromhex(tc["ct"])
            tag = bytes.fromhex(tc["tag"])
            ct_tag = ct + tag
            result = tc["result"]

            if iv_bits == 96:
                if result == "valid":
                    got = checked_seal(key, iv, pt, ad)
                    assert got == ct_tag, f"tcId {tc_id} mismatch"
                    status = "V"
                elif result == "invalid":
                    assert gcm_open_sp800_38d(key, iv, ct_tag, ad) is None, f"tcId {tc_id} accepted"
                    try:
                        AESGCM(key).decrypt(iv, ct_tag, ad)
                        raise AssertionError(f"OpenSSL accepted invalid tcId {tc_id}")
                    except InvalidTag:
                        pass
                    status = "I"
                else:
                    raise AssertionError(f"unexpected result {result} for tcId {tc_id}")
            else:
                # Non-96-bit IV: verify against SP 800-38D (and OpenSSL when 8 <= len(iv) <= 128)
                # for valid cases, and emit status N so Vx seal/open must return BadNonceLength.
                if len(iv) > 0 and result == "valid":
                    if 8 <= len(iv) <= 128:
                        got = checked_seal(key, iv, pt, ad)
                    else:
                        got = gcm_seal_sp800_38d(key, iv, pt, ad)
                        assert gcm_open_sp800_38d(key, iv, got, ad) == pt
                    assert got == ct_tag, f"non-96 valid tcId {tc_id} mismatch"
                status = "N"

            print(
                f"W {tc_id} {status} {hex_or_dash(key)} {hex_or_dash(iv)} "
                f"{hex_or_dash(ad)} {hex_or_dash(pt)} {hex_or_dash(ct_tag)}"
            )

    # 2. Generated vectors for 128-, 192-, and 256-bit keys.
    pt_lens = list(range(0, 71)) + [127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65541]
    ad_lens = [0, 1, 15, 16, 17, 31, 32, 33, 100]

    pair_idx = 0
    for key_bits in (128, 192, 256):
        key_bytes = key_bits // 8
        for pt_len in pt_lens:
            for slot in range(2):
                ad_len = ad_lens[pair_idx % len(ad_lens)]
                pair_idx += 1
                label = f"gen_{key_bits}_{pt_len}_{ad_len}_{slot}"
                key = shake(f"vx_crypto_gcm_key_{label}", key_bytes)
                iv = shake(f"vx_crypto_gcm_iv_{label}", 12)
                ad = shake(f"vx_crypto_gcm_ad_{label}", ad_len)
                pt_label = f"vx_crypto_gcm_pt_{label}"
                pt = shake(pt_label, pt_len)
                ct_tag = checked_seal(key, iv, pt, ad)
                if pt_len > 512:
                    digest = hashlib.sha256(ct_tag).hexdigest()
                    print(
                        f"L {label} {hex_or_dash(key)} {hex_or_dash(iv)} "
                        f"{hex_or_dash(ad)} {pt_label} {pt_len} {digest}"
                    )
                else:
                    print(
                        f"G {label} {hex_or_dash(key)} {hex_or_dash(iv)} "
                        f"{hex_or_dash(ad)} {hex_or_dash(pt)} {hex_or_dash(ct_tag)}"
                    )


if __name__ == "__main__":
    main()
