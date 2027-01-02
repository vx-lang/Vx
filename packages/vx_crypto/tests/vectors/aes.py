#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors for AES-128, AES-192, and AES-256 as text records for
tests/frontend/pass/packages/vx_crypto_aes.vx.

Usage:
  python3 -I aes.py > aes.txt

The script implements the AES forward cipher from FIPS 197 (updated May 9, 2023), verifies the
S-box against the algebraic definition in section 5.1.1, verifies the Appendix A key schedules
and Appendix B block, and cross-checks every record against OpenSSL through the Python
`cryptography` package (AES-ECB). Any mismatch stops the script.

Other vector scripts in this directory (such as gcm.py) import `aes_key_expansion`,
`aes_encrypt_block`, and `aes_encrypt_ecb` from this module.

Record formats (bytes are lowercase hex, "-" is empty):
  F <label> <key> <pt> <ct>
  S <label> <key> <sha256> <first_block> <last_block>
  R <label> <key> <pt> <ct>
  C <label> <key> <prefix> <counter_u32_hex> <n_blocks> <keystream>
"""

import hashlib
import struct

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

HEADER = """# Test vectors for AES-128, AES-192, and AES-256 (forward cipher and CTR32 keystream).
# packages/vx_crypto/tests/vectors/aes.py made this file.
# Sources and licenses:
# - Source F: NIST FIPS 197 (updated May 9, 2023, work of the US government, public domain),
#   Appendix B (AES-128 block) and standard test vectors for 00112233445566778899aabbccddeeff
#   with keys 000102...0f, 000102...17, and 000102...1f.
# - Source S: S-box sweep of this project (Apache-2.0 WITH LLVM-exception). 1024 blocks (256
#   batches of 4 blocks) per key size so every one of the 64 byte places of a 4-block batch
#   enters the first SubBytes with every byte value 0..255. Plaintext byte 64*t + p is
#   ((t + p) mod 256) XOR key[p mod 16]. OpenSSL (AES-ECB) checked all 16384 output bytes.
# - Source R: random ECB vectors of this project (Apache-2.0 WITH LLVM-exception), made with
#   SHAKE-256 of a label for 1..9, 16, 17, and 64 blocks per key size. Checked with OpenSSL.
# - Source C: CTR32 keystream vectors of this project (Apache-2.0 WITH LLVM-exception),
#   following inc32 of NIST SP 800-38D section 6.2 (work of the US government, public domain),
#   with counters 0, 1, 2, 0x12345678, 0x0102FFFE, 0xFFFFFFFD, 0xFFFFFFFE, and 0xFFFFFFFF for
#   1..9 blocks per key size. Checked with OpenSSL.
# Record formats (bytes are lowercase hex):
#   F <label> <key> <pt> <ct>
#   S <label> <key> <sha256> <first_block> <last_block>
#   R <label> <key> <pt> <ct>
#   C <label> <key> <prefix> <counter_u32_hex> <n_blocks> <keystream>"""

# FIPS 197 section 5.1.1, Table 4.
FIPS197_SBOX = (
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
)

# FIPS 197 section 5.2, Table 5: first byte of Rcon[1..10].
FIPS197_RCON = (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36)


def xtime(b):
    """Multiplies byte b by x in GF(2^8) modulo x^8 + x^4 + x^3 + x + 1 (FIPS 197 Eq. 4.5)."""
    return ((b << 1) ^ (0x1B if (b & 0x80) else 0)) & 0xFF


def gf_mul(a, b):
    """Multiplies two bytes in GF(2^8) modulo m(x) (FIPS 197 section 4.2)."""
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        a = xtime(a)
        b >>= 1
    return p


def sbox_from_definition(b):
    """Computes SBOX(b) from the algebraic definition in FIPS 197 sections 4.4 and 5.1.1."""
    # b^254 is b^-1 for b != 0 and 0 for b == 0 (Eq. 4.11 and Eq. 5.2).
    inv = 1
    base = b
    exp = 254
    while exp > 0:
        if exp & 1:
            inv = gf_mul(inv, base)
        base = gf_mul(base, base)
        exp >>= 1
    # Affine transformation over GF(2) (Eq. 5.3).
    out = 0x63
    for i in range(8):
        bit = (
            ((inv >> i) & 1)
            ^ ((inv >> ((i + 4) % 8)) & 1)
            ^ ((inv >> ((i + 5) % 8)) & 1)
            ^ ((inv >> ((i + 6) % 8)) & 1)
            ^ ((inv >> ((i + 7) % 8)) & 1)
        )
        out ^= bit << i
    return out


def verify_sbox():
    """Checks FIPS197_SBOX against the algebraic definition for all 256 byte values."""
    for b in range(256):
        got = sbox_from_definition(b)
        assert got == FIPS197_SBOX[b], (hex(b), hex(got), hex(FIPS197_SBOX[b]))


def aes_key_expansion(key):
    """Expands a 16-, 24-, or 32-byte key into Nr + 1 round keys of 16 bytes (FIPS 197 sec. 5.2)."""
    if len(key) == 16:
        nk, nr = 4, 10
    elif len(key) == 24:
        nk, nr = 6, 12
    elif len(key) == 32:
        nk, nr = 8, 14
    else:
        raise ValueError(f"bad AES key length: {len(key)}")
    w = [list(key[4 * i : 4 * i + 4]) for i in range(nk)]
    for i in range(nk, 4 * (nr + 1)):
        t = list(w[i - 1])
        if i % nk == 0:
            t = [FIPS197_SBOX[t[1]], FIPS197_SBOX[t[2]], FIPS197_SBOX[t[3]], FIPS197_SBOX[t[0]]]
            t[0] ^= FIPS197_RCON[i // nk - 1]
        elif nk > 6 and i % nk == 4:
            t = [FIPS197_SBOX[b] for b in t]
        prev = w[i - nk]
        w.append([prev[k] ^ t[k] for k in range(4)])
    round_keys = []
    for r in range(nr + 1):
        rk = bytearray()
        for c in range(4):
            rk.extend(w[4 * r + c])
        round_keys.append(bytes(rk))
    return round_keys


def aes_encrypt_block(block, round_keys):
    """Runs FIPS 197 CIPHER() on one 16-byte block."""
    assert len(block) == 16
    nr = len(round_keys) - 1
    s = [block[i] ^ round_keys[0][i] for i in range(16)]
    for r in range(1, nr + 1):
        # SubBytes (section 5.1.1).
        s = [FIPS197_SBOX[b] for b in s]
        # ShiftRows (section 5.1.2): s'[r + 4c] = s[r + 4*((c + r) mod 4)].
        s = [
            s[0], s[5], s[10], s[15],
            s[4], s[9], s[14], s[3],
            s[8], s[13], s[2], s[7],
            s[12], s[1], s[6], s[11],
        ]
        # MixColumns (section 5.1.3), omitted in the final round.
        if r < nr:
            m = [0] * 16
            for c in range(4):
                o = 4 * c
                a0, a1, a2, a3 = s[o], s[o + 1], s[o + 2], s[o + 3]
                t = a0 ^ a1 ^ a2 ^ a3
                m[o] = a0 ^ t ^ xtime(a0 ^ a1)
                m[o + 1] = a1 ^ t ^ xtime(a1 ^ a2)
                m[o + 2] = a2 ^ t ^ xtime(a2 ^ a3)
                m[o + 3] = a3 ^ t ^ xtime(a3 ^ a0)
            s = m
        # AddRoundKey (section 5.1.4).
        rk = round_keys[r]
        s = [s[i] ^ rk[i] for i in range(16)]
    return bytes(s)


def aes_encrypt_ecb(key, data):
    """Runs FIPS 197 CIPHER() on each 16-byte block of data."""
    assert len(data) % 16 == 0
    rks = aes_key_expansion(key)
    out = bytearray()
    for off in range(0, len(data), 16):
        out.extend(aes_encrypt_block(data[off : off + 16], rks))
    return bytes(out)


def openssl_aes_ecb(key, data):
    """Encrypts data with OpenSSL AES-ECB via python-cryptography."""
    enc = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
    return enc.update(data) + enc.finalize()


def checked_ecb(key, data):
    """Computes AES-ECB with both our FIPS 197 implementation and OpenSSL and asserts equality."""
    got = aes_encrypt_ecb(key, data)
    want = openssl_aes_ecb(key, data)
    assert got == want, (len(key), len(data), got[:32].hex(), want[:32].hex())
    return got


def shake(label, n):
    """Generates n deterministic bytes from SHAKE-256 of a domain-separated label."""
    return hashlib.shake_256(("vx_crypto aes " + label).encode()).digest(n)


def verify_fips197_appendices():
    """Checks key expansion last round keys from FIPS 197 Appendix A and Appendix B ciphertext."""
    # Appendix A.1 (AES-128)
    rk128 = aes_key_expansion(bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c"))
    assert rk128[10] == bytes.fromhex("d014f9a8c9ee2589e13f0cc8b6630ca6")
    # Appendix A.2 (AES-192)
    rk192 = aes_key_expansion(bytes.fromhex("8e73b0f7da0e6452c810f32b809079e562f8ead2522c6b7b"))
    assert rk192[12] == bytes.fromhex("e98ba06f448c773c8ecc720401002202")
    # Appendix A.3 (AES-256)
    rk256 = aes_key_expansion(
        bytes.fromhex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4")
    )
    assert rk256[14] == bytes.fromhex("fe4890d1e6188d0b046df344706c631e")
    # Appendix B
    ct = aes_encrypt_block(bytes.fromhex("3243f6a8885a308d313198a2e0370734"), rk128)
    assert ct == bytes.fromhex("3925841d02dc09fbdc118597196a0b32")


def main():
    verify_sbox()
    verify_fips197_appendices()

    print(HEADER)

    # 1. FIPS 197 Appendix B and standard known-answer vectors for 128-, 192-, and 256-bit keys.
    fips_vectors = [
        (
            "appendix_b",
            bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c"),
            bytes.fromhex("3243f6a8885a308d313198a2e0370734"),
            bytes.fromhex("3925841d02dc09fbdc118597196a0b32"),
        ),
        (
            "std_128",
            bytes(range(16)),
            bytes.fromhex("00112233445566778899aabbccddeeff"),
            bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a"),
        ),
        (
            "std_192",
            bytes(range(24)),
            bytes.fromhex("00112233445566778899aabbccddeeff"),
            bytes.fromhex("dda97ca4864cdfe06eaf70a0ec0d7191"),
        ),
        (
            "std_256",
            bytes(range(32)),
            bytes.fromhex("00112233445566778899aabbccddeeff"),
            bytes.fromhex("8ea2b7ca516745bfeafc49904b496089"),
        ),
    ]
    for label, key, pt, expected_ct in fips_vectors:
        ct = checked_ecb(key, pt)
        assert ct == expected_ct, (label, ct.hex(), expected_ct.hex())
        print(f"F {label} {key.hex()} {pt.hex()} {ct.hex()}")

    # 2. S-box sweep for each key size: 1024 blocks (256 batches of 4 blocks).
    # Byte p (0..63) of batch t (0..255) enters the first SubBytes with (t + p) mod 256.
    for key_bits in (128, 192, 256):
        key = shake(f"sbox_sweep key {key_bits}", key_bits // 8)
        pt = bytearray(1024 * 16)
        for t in range(256):
            base = t * 64
            for p in range(64):
                pt[base + p] = ((t + p) & 0xFF) ^ key[p & 15]
        ct = checked_ecb(key, bytes(pt))
        digest = hashlib.sha256(ct).hexdigest()
        first_block = ct[:16].hex()
        last_block = ct[-16:].hex()
        print(f"S sweep_{key_bits} {key.hex()} {digest} {first_block} {last_block}")

    # 3. Random ECB records from SHAKE-256: 1..9, 16, 17, and 64 blocks per key size.
    ecb_counts = (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 64)
    for key_bits in (128, 192, 256):
        for n_blocks in ecb_counts:
            label = f"ecb_{key_bits}_{n_blocks}"
            key = shake(label + " key", key_bits // 8)
            pt = shake(label + " pt", n_blocks * 16)
            ct = checked_ecb(key, pt)
            print(f"R {label} {key.hex()} {pt.hex()} {ct.hex()}")

    # 4. CTR32 keystream records with distinct bytes, mid-word carry, and 32-bit wrap,
    # for 1..9 blocks per key size.
    counters = (0, 1, 2, 0x12345678, 0x0102FFFE, 0xFFFFFFFD, 0xFFFFFFFE, 0xFFFFFFFF)
    for key_bits in (128, 192, 256):
        for ctr in counters:
            for n_blocks in range(1, 10):
                label = f"ctr_{key_bits}_{ctr:08x}_{n_blocks}"
                key = shake(label + " key", key_bits // 8)
                prefix = shake(label + " prefix", 12)
                blocks = bytearray()
                for i in range(n_blocks):
                    c = (ctr + i) & 0xFFFFFFFF
                    blocks.extend(prefix)
                    blocks.extend(struct.pack(">I", c))
                ks = checked_ecb(key, bytes(blocks))
                print(f"C {label} {key.hex()} {prefix.hex()} {ctr:08x} {n_blocks} {ks.hex()}")


if __name__ == "__main__":
    main()
