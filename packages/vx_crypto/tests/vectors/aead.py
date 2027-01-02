#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Builds packages/vx_crypto/tests/vectors/aead.txt from RFC 8439,
draft-irtf-cfrg-xchacha-03, C2SP/wycheproof, and vectors of this project.

Usage: python3 -I aead.py <wycheproof-folder> > aead.txt

<wycheproof-folder> is C2SP/wycheproof at commit cb2308fa39a7. The script needs the Python
package `cryptography`, which computes ChaCha20-Poly1305 with OpenSSL.

Record format (one record per line, lowercase hex bytes, "-" for empty):

  K <id> <key> <nonce> <otk>
    Poly1305 one-time key generation test (RFC 8439 section 2.6.2 and Appendix A.4).

  R <id> <key> <nonce> <aad> <plaintext> <ciphertext_and_tag>
    RFC 8439 (section 2.8.2, Appendix A.5) and draft-irtf-cfrg-xchacha-03 (Appendix A.3.1).

  M <id> <key> <nonce> <aad> <plaintext> <ciphertext_and_tag>
    A vector of this project, with a 12-byte nonce (ChaCha20-Poly1305) or a 24-byte nonce
    (XChaCha20-Poly1305). SHAKE-256 of a label gives the inputs, and OpenSSL the output. For
    XChaCha20-Poly1305, the Python HChaCha20 below gives the key that OpenSSL uses.

  W <suite> <tcId> <V|I> <key> <nonce> <aad> <plaintext> <ciphertext_and_tag>
    Wycheproof AEAD test case. <suite> is C (chacha20_poly1305_test) or
    X (xchacha20_poly1305_test). <V|I> is V for valid or I for invalid.

  E <id> <key> <nonce> <aad> <plaintext> <ciphertext_and_tag>
    Poly1305 mod 2^130 - 5 carry and final-reduction boundary AEAD vectors. We made each vector
    by solving a 16-byte AAD block modulo 2^130 - 5 for a fixed key, nonce, and empty plaintext
    so the unreduced 5-limb accumulator hits a boundary state.

The script checks every RFC vector and every valid vector with a plain Python implementation of
RFC 8439 and draft-irtf-cfrg-xchacha-03. It checks each M and E vector with OpenSSL too.
"""

import hashlib
import json
import os
import struct
import sys


# Pure-Python reference implementation of RFC 8439 and draft-irtf-cfrg-xchacha-03
# used only to sanity-check the vectors emitted by this script.

def _rotl32(v, n):
    return ((v << n) & 0xFFFFFFFF) | (v >> (32 - n))


def _qround(s, a, b, c, d):
    s[a] = (s[a] + s[b]) & 0xFFFFFFFF
    s[d] = _rotl32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotl32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b]) & 0xFFFFFFFF
    s[d] = _rotl32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotl32(s[b] ^ s[c], 7)


def _chacha20_core(state):
    w = list(state)
    for _ in range(10):
        _qround(w, 0, 4, 8, 12)
        _qround(w, 1, 5, 9, 13)
        _qround(w, 2, 6, 10, 14)
        _qround(w, 3, 7, 11, 15)
        _qround(w, 0, 5, 10, 15)
        _qround(w, 1, 6, 11, 12)
        _qround(w, 2, 7, 8, 13)
        _qround(w, 3, 4, 9, 14)
    return w


def _chacha20_block(key, counter, nonce):
    consts = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)
    state = list(consts) + list(struct.unpack("<8I", key)) + [counter] + list(struct.unpack("<3I", nonce))
    w = _chacha20_core(state)
    out = [(w[i] + state[i]) & 0xFFFFFFFF for i in range(16)]
    return struct.pack("<16I", *out)


def _hchacha20(key, nonce16):
    consts = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)
    state = list(consts) + list(struct.unpack("<8I", key)) + list(struct.unpack("<4I", nonce16))
    w = _chacha20_core(state)
    return struct.pack("<8I", w[0], w[1], w[2], w[3], w[12], w[13], w[14], w[15])


def _chacha20_xor(key, counter, nonce, data):
    out = bytearray(len(data))
    for off in range(0, len(data), 64):
        blk = _chacha20_block(key, counter, nonce)
        counter = (counter + 1) & 0xFFFFFFFF
        chunk = data[off:off + 64]
        for i, b in enumerate(chunk):
            out[off + i] = b ^ blk[i]
    return bytes(out)


def _poly1305(key, msg):
    p = (1 << 130) - 5
    r = int.from_bytes(key[:16], "little") & 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(key[16:], "little")
    h = 0
    for i in range(0, len(msg), 16):
        n = int.from_bytes(msg[i:i + 16] + b"\x01", "little")
        h = ((h + n) * r) % p
    return ((h + s) & ((1 << 128) - 1)).to_bytes(16, "little")


def _pad16(data):
    rem = len(data) % 16
    return b"" if rem == 0 else b"\x00" * (16 - rem)


def _aead_seal(key, nonce, pt, aad):
    if len(nonce) == 24:
        key = _hchacha20(key, nonce[:16])
        nonce = b"\x00\x00\x00\x00" + nonce[16:]
    otk = _chacha20_block(key, 0, nonce)[:32]
    ct = _chacha20_xor(key, 1, nonce, pt)
    mac_data = aad + _pad16(aad) + ct + _pad16(ct) + struct.pack("<QQ", len(aad), len(ct))
    tag = _poly1305(otk, mac_data)
    return ct + tag


# RFC 8439 section 2.6.2 and Appendix A.4: Poly1305 one-time key generation vectors.
RFC8439_OTK_VECTORS = [
    # RFC 8439 section 2.6.2
    (
        "rfc8439:2.6.2",
        "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f",
        "000000000001020304050607",
        "8ad5a08b905f81cc815040274ab29471a833b637e3fd0da508dbb8e2fdd1a646",
    ),
    # RFC 8439 Appendix A.4, Test Vector #1
    (
        "rfc8439:A.4#1",
        "00" * 32,
        "00" * 12,
        "76b8e0ada0f13d90405d6ae55386bd28bdd219b8a08ded1aa836efcc8b770dc7",
    ),
    # RFC 8439 Appendix A.4, Test Vector #2
    (
        "rfc8439:A.4#2",
        "00" * 31 + "01",
        "00" * 11 + "02",
        "ecfa254f845f647473d3cb140da9e87606cb33066c447b87bc2666dde3fbb739",
    ),
    # RFC 8439 Appendix A.4, Test Vector #3
    (
        "rfc8439:A.4#3",
        "1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0",
        "00" * 11 + "02",
        "965e3bc6f9ec7ed9560808f4d229f94b137ff275ca9b3fcbdd59deaad23310ae",
    ),
]

# RFC 8439 section 2.8.2, Appendix A.5, and draft-irtf-cfrg-xchacha-03 Appendix A.3.1.
RFC_AEAD_VECTORS = [
    # RFC 8439 section 2.8.2 ("Sunscreen", 114 bytes)
    (
        "rfc8439:2.8.2",
        "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f",
        "070000004041424344454647",
        "50515253c0c1c2c3c4c5c6c7",
        (
            b"Ladies and Gentlemen of the class of '99: If I could offer you "
            b"only one tip for the future, sunscreen would be it."
        ).hex(),
        (
            "d31a8d34648e60db7b86afbc53ef7ec2"
            "a4aded51296e08fea9e2b5a736ee62d6"
            "3dbea45e8ca9671282fafb69da92728b"
            "1a71de0a9e060b2905d6a5b67ecd3b36"
            "92ddbd7f2d778b8c9803aee328091b58"
            "fab324e4fad675945585808b4831d7bc"
            "3ff4def08e4b7a9de576d26586cec64b"
            "6116"
            "1ae10b594f09e26a7e902ecbd0600691"
        ),
    ),
    # RFC 8439 Appendix A.5 ("Internet-Drafts", 265 bytes)
    (
        "rfc8439:A.5",
        "1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0",
        "000000000102030405060708",
        "f33388860000000000004e91",
        (
            b"Internet-Drafts are draft documents valid for a maximum of six months "
            b"and may be updated, replaced, or obsoleted by other documents at any "
            b"time. It is inappropriate to use Internet-Drafts as reference material "
            b"or to cite them other than as /\xe2\x80\x9cwork in progress./\xe2\x80\x9d"
        ).hex(),
        (
            "64a0861575861af460f062c79be643bd"
            "5e805cfd345cf389f108670ac76c8cb2"
            "4c6cfc18755d43eea09ee94e382d26b0"
            "bdb7b73c321b0100d4f03b7f355894cf"
            "332f830e710b97ce98c8a84abd0b9481"
            "14ad176e008d33bd60f982b1ff37c855"
            "9797a06ef4f0ef61c186324e2b350638"
            "3606907b6a7c02b0f9f6157b53c867e4"
            "b9166c767b804d46a59b5216cde7a4e9"
            "9040c5a40433225ee282a1b0a06c523e"
            "af4534d7f83fa1155b0047718cbc546a"
            "0d072b04b3564eea1b422273f548271a"
            "0bb2316053fa76991955ebd63159434e"
            "cebb4e466dae5a1073a6727627097a10"
            "49e617d91d361094fa68f0ff77987130"
            "305beaba2eda04df997b714d6c6f2c29"
            "a6ad5cb4022b02709b"
            "eead9d67890cbb22392336fea1851f38"
        ),
    ),
    # draft-irtf-cfrg-xchacha-03 Appendix A.3.1 ("Sunscreen", 114 bytes, 24-byte nonce)
    (
        "xchacha:A.3.1",
        "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f",
        "404142434445464748494a4b4c4d4e4f5051525354555657",
        "50515253c0c1c2c3c4c5c6c7",
        (
            b"Ladies and Gentlemen of the class of '99: If I could offer you "
            b"only one tip for the future, sunscreen would be it."
        ).hex(),
        (
            "bd6d179d3e83d43b9576579493c0e939"
            "572a1700252bfaccbed2902c21396cbb"
            "731c7f1b0b4aa6440bf3a82f4eda7e39"
            "ae64c6708c54c216cb96b72e1213b452"
            "2f8c9ba40db5d945b11b69b982c1bb9e"
            "3f3fac2bc369488f76b2383565d3fff9"
            "21f9664c97637da9768812f615c68b13"
            "b52e"
            "c0875924c1c7987947deafd8780acf49"
        ),
    ),
]


# Poly1305 mod 2^130 - 5 final-carry and reduction boundary AEAD vectors. The script checks each
# tag against OpenSSL.
POLY_BOUNDARY_AEAD_VECTORS = [
    # Accumulator before final reduction equals 2^130 - 6 (no subtract of p).
    (
        "poly_edge:p_minus_1",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        "000000000000000000000000",
        "d5692aa2853150bdf7dc5ccb187af01a",
        "",
        "8435d86fbcde6accb2cc7d4cd8ea2492",
    ),
    # Accumulator before final reduction equals 2^130 - 5 (full carry g0..g4 and subtract p).
    (
        "poly_edge:exact_p",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        "000000000000000002000000",
        "ea6dd772260d30aaa207ccd38bc27d8a",
        "",
        "eb82facba5172800e3f08400e01872b0",
    ),
    # Accumulator before final reduction carries from limb 1 through limbs 2 and 3 into limb 4.
    (
        "poly_edge:carry_h3",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        "000000000000000009000000",
        "6924f526bf554ce7154b3c8674d8d503",
        "",
        "0d09a9555a79aec265b8dd2f5744a646",
    ),
]


def fmt_hex(h):
    return h.lower() if h else "-"


def find_wycheproof_file(wp_dir, filename):
    for candidate in (
        os.path.join(wp_dir, filename),
        os.path.join(wp_dir, "testvectors_v1", filename),
    ):
        if os.path.isfile(candidate):
            return candidate
    sys.exit(f"could not find {filename} under {wp_dir}")


def parse_wycheproof(path, expected_count):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cases = []
    for group in data["testGroups"]:
        for tc in group["tests"]:
            cases.append(tc)
    if len(cases) != expected_count:
        sys.exit(f"expected {expected_count} Wycheproof cases in {path}, found {len(cases)}")
    return cases


def openssl_seal(key, nonce, pt, aad):
    """ChaCha20-Poly1305 of OpenSSL. A 24-byte nonce takes the HChaCha20 subkey first."""
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    if len(nonce) == 24:
        key, nonce = _hchacha20(key, nonce[:16]), bytes(4) + nonce[16:]
    return ChaCha20Poly1305(key).encrypt(nonce, pt, aad)


def seal_both(key, nonce, pt, aad):
    """The output of OpenSSL, after a check that the Python code gives the same."""
    got = openssl_seal(key, nonce, pt, aad)
    if got != _aead_seal(key, nonce, pt, aad):
        sys.exit(f"OpenSSL and the Python code differ for a {len(nonce)}-byte nonce")
    return got


def shake(label, n):
    return hashlib.shake_256(("vx_crypto aead " + label).encode()).digest(n)


# The lengths of the associated data and of the plaintext of the vectors of this project: each
# side of a 16-byte boundary, where Poly1305 pads, and of a 64-byte boundary, where ChaCha20 starts
# a block.
AAD_LENGTHS = [0, 1, 12, 15, 16, 17, 31, 32, 33, 64]
PT_LENGTHS = [0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 1000]


def made_vectors():
    out = []
    for kind, nonce_bytes, count, step_a, step_p in (("chacha20", 12, 48, 1, 1), ("xchacha20", 24, 24, 3, 5)):
        for i in range(count):
            label = f"{kind} {i}"
            key = shake(label + " key", 32)
            nonce = shake(label + " nonce", nonce_bytes)
            aad = shake(label + " aad", AAD_LENGTHS[(i * step_a) % len(AAD_LENGTHS)])
            pt = shake(label + " plaintext", PT_LENGTHS[(i * step_p) % len(PT_LENGTHS)])
            out.append((f"vx:{kind}:{i + 1}", key, nonce, aad, pt, seal_both(key, nonce, pt, aad)))
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    wp_dir = sys.argv[1]
    wp_cc_path = find_wycheproof_file(wp_dir, "chacha20_poly1305_test.json")
    wp_xc_path = find_wycheproof_file(wp_dir, "xchacha20_poly1305_test.json")

    wp_cc = parse_wycheproof(wp_cc_path, 325)
    wp_xc = parse_wycheproof(wp_xc_path, 315)

    lines = [
        "# Test vectors for packages/vx_crypto/aead.vx.",
        "# Generated by packages/vx_crypto/tests/vectors/aead.py.",
        "#",
        "# Sources:",
        "# - RFC 8439, ChaCha20 and Poly1305 for IETF Protocols, sections 2.6.2, 2.8.2,",
        "#   Appendix A.4, and Appendix A.5 (IETF Trust).",
        "# - draft-irtf-cfrg-xchacha-03, Appendix A.3.1 (IETF Trust).",
        "# - C2SP/wycheproof at commit cb2308fa39a7 (Apache-2.0):",
        "#   chacha20_poly1305_test.json (325 cases, 69 invalid) and",
        "#   xchacha20_poly1305_test.json (315 cases, 69 invalid).",
        "# - Vectors of this project (M): SHAKE-256 gives the inputs, and OpenSSL the outputs.",
        "# - Poly1305 mod 2^130 - 5 carry and reduction boundary vectors (E), checked with OpenSSL.",
    ]

    for vid, key, nonce, otk in RFC8439_OTK_VECTORS:
        got = _chacha20_block(bytes.fromhex(key), 0, bytes.fromhex(nonce))[:32].hex()
        assert got == otk, (vid, got, otk)
        lines.append(f"K {vid} {fmt_hex(key)} {fmt_hex(nonce)} {fmt_hex(otk)}")

    for vid, key, nonce, aad, pt, out in RFC_AEAD_VECTORS:
        got = seal_both(bytes.fromhex(key), bytes.fromhex(nonce), bytes.fromhex(pt), bytes.fromhex(aad)).hex()
        assert got == out, (vid, got, out)
        lines.append(f"R {vid} {fmt_hex(key)} {fmt_hex(nonce)} {fmt_hex(aad)} {fmt_hex(pt)} {fmt_hex(out)}")

    for vid, key, nonce, aad, pt, out in made_vectors():
        lines.append(f"M {vid} {fmt_hex(key.hex())} {fmt_hex(nonce.hex())} {fmt_hex(aad.hex())} {fmt_hex(pt.hex())} {fmt_hex(out.hex())}")

    for suite, cases in (("C", wp_cc), ("X", wp_xc)):
        for tc in cases:
            res = tc["result"]
            assert res in ("valid", "invalid"), (suite, tc["tcId"], res)
            flag = "V" if res == "valid" else "I"
            key = tc["key"]
            nonce = tc["iv"]
            aad = tc["aad"]
            pt = tc["msg"]
            out = tc["ct"] + tc["tag"]
            if res == "valid":
                got = _aead_seal(bytes.fromhex(key), bytes.fromhex(nonce), bytes.fromhex(pt), bytes.fromhex(aad)).hex()
                assert got == out.lower(), (suite, tc["tcId"], got, out)
            lines.append(
                f"W {suite} {tc['tcId']} {flag} {fmt_hex(key)} {fmt_hex(nonce)} "
                f"{fmt_hex(aad)} {fmt_hex(pt)} {fmt_hex(out)}"
            )

    for vid, key, nonce, aad, pt, out in POLY_BOUNDARY_AEAD_VECTORS:
        got = seal_both(bytes.fromhex(key), bytes.fromhex(nonce), bytes.fromhex(pt), bytes.fromhex(aad)).hex()
        assert got == out, (vid, got, out)
        lines.append(f"E {vid} {fmt_hex(key)} {fmt_hex(nonce)} {fmt_hex(aad)} {fmt_hex(pt)} {fmt_hex(out)}")

    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
