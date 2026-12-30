#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors for scalar25519 as text records that
tests/frontend/pass/packages/vx_crypto_scalar25519.vx reads from stdin.

Usage:
  scalar25519.py > scalar25519.txt

Sources:
- RFC 8032 sections 5.1 (group order L), 5.1.5 (clamping) and 6 (point multiplication used here
  to cross-check Go's clamping vectors against libsodium.js outputs).
- Go standard library at commit d8a24c1c9c55 (BSD-3-Clause, Copyright The Go Authors),
  crypto/internal/fips140/edwards25519/scalar_test.go: the three clamping inputs from
  TestScalarSetBytesWithClamping (libsodium.js 1.0.18), the NAF scalar and expected width-5 NAF
  from TestScalarNonAdjacentForm, and the edge-case patterns of TestScalarSetCanonicalBytes.
- Python exact integer arithmetic for all modular reductions, arithmetic operations, signed
  radix-16 digits and width-w NAF digits on deterministic seeded random inputs and edge cases.

Record formats (one per line, bytes in lowercase hex, little-endian):
  C <valid:0|1> <32-byte-hex>
      Canonical check: 1 if value < L, 0 if value >= L.
  U <64-byte-hex> <32-byte-expected-hex>
      Uniform reduction: scalar_from_uniform_bytes(in) == in mod L.
  K <32-byte-hex> <32-byte-expected-hex>
      Clamping: scalar_from_bytes_with_clamping(in) == clamp(in) mod L.
  M <a-hex> <b-hex> <c-hex> <muladd-hex> <add-hex> <sub-hex> <neg-hex> <mul-hex>
      Arithmetic on canonical scalars a, b, c:
      a*b+c, a+b, a-b, -a, a*b (all mod L).
  R <32-byte-hex> <64 comma-separated signed integers>
      Signed radix-16 digits of a canonical scalar.
  N <w> <32-byte-hex> <256 comma-separated signed integers>
      Width-w non-adjacent form of a public 32-byte scalar with top bit 0.
"""
import random

L = 2**252 + 27742317777372353535851937790883648493

# RFC 8032 section 5.1 curve parameters for cross-checking Go's libsodium.js clamping vectors.
P = 2**255 - 19
D = (-121665 * pow(121666, P - 2, P)) % P
BY = (4 * pow(5, P - 2, P)) % P
BX = 15112221349535400772501151409588531511454012693041857206046113283949847762202


def point_add(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    t = (D * x1 * x2 * y1 * y2) % P
    x3 = ((x1 * y2 + x2 * y1) * pow((1 + t) % P, P - 2, P)) % P
    y3 = ((y1 * y2 + x1 * x2) * pow((1 - t) % P, P - 2, P)) % P
    return (x3, y3)


def point_base_mult(s):
    res = (0, 1)
    addend = (BX, BY)
    while s > 0:
        if s & 1:
            res = point_add(res, addend)
        addend = point_add(addend, addend)
        s >>= 1
    return res


def point_encode(pt):
    x, y = pt
    b = bytearray(y.to_bytes(32, "little"))
    if x & 1:
        b[31] |= 0x80
    return bytes(b).hex()


def clamp_bytes(b):
    assert len(b) == 32
    out = bytearray(b)
    out[0] &= 248
    out[31] &= 63
    out[31] |= 64
    return bytes(out)


def clamp_scalar(b):
    c = clamp_bytes(b)
    return (int.from_bytes(c, "little") % L).to_bytes(32, "little")


def signed_radix16(b):
    assert len(b) == 32 and b[31] <= 127
    digits = []
    for byte in b:
        digits.append(byte & 15)
        digits.append((byte >> 4) & 15)
    for i in range(63):
        carry = (digits[i] + 8) >> 4
        digits[i] -= carry << 4
        digits[i + 1] += carry
    # Verify invariants independently.
    assert all(-8 <= d < 8 for d in digits)
    val = sum(d * (16**i) for i, d in enumerate(digits))
    assert val == int.from_bytes(b, "little")
    return digits


def naf(b, w):
    assert len(b) == 32 and b[31] <= 127 and 2 <= w <= 8
    val = int.from_bytes(b, "little")
    out = [0] * 256
    width = 1 << w
    half = width >> 1
    mask = width - 1
    k = val
    pos = 0
    while pos < 256 and k > 0:
        if k & 1:
            d = k & mask
            if d >= half:
                d -= width
            out[pos] = d
            k -= d
            k >>= w
            pos += w
        else:
            k >>= 1
            pos += 1
    assert k == 0
    # Verify NAF invariants independently.
    for i, d in enumerate(out):
        if d != 0:
            assert (d & 1) == 1 and -(half - 1) <= d <= (half - 1)
            for j in range(i + 1, min(i + w, 256)):
                assert out[j] == 0
    assert sum(d * (1 << i) for i, d in enumerate(out)) == val
    return out


# Go's TestScalarSetBytesWithClamping vectors (generated with libsodium.js 1.0.18).
GO_CLAMP_VECTORS = [
    ("633d368491364dc9cd4c1bf891b1d59460face1644813240a313e61f2c88216e",
     "1d87a9026fd0126a5736fe1628c95dd419172b5b618457e041c9c861b2494a94"),
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "693e47972caf527c7883ad1b39822f026f47db2ab0e1919955b8993aa04411d1"),
    ("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
     "12e9a68b73fd5aacdbcaf3e88c46fea6ebedb1aa84eed1842f07f8edab65e3a7"),
]

# Go's TestScalarNonAdjacentForm vector (curve25519-dalek / Go scalar_test.go).
GO_NAF_SCALAR = bytes([
    0x1a, 0x0e, 0x97, 0x8a, 0x90, 0xf6, 0x62, 0x2d,
    0x37, 0x47, 0x02, 0x3f, 0x8a, 0xd8, 0x26, 0x4d,
    0xa7, 0x58, 0xaa, 0x1b, 0x88, 0xe0, 0x40, 0xd1,
    0x58, 0x9e, 0x7b, 0x7f, 0x23, 0x76, 0xef, 0x09,
])
GO_NAF_W5 = [
    0, 13, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, -9, 0, 0, 0, 0, -11, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1,
    0, 0, 0, 0, 9, 0, 0, 0, 0, -5, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 11, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0,
    -9, 0, 0, 0, 0, 0, -3, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 9, 0,
    0, 0, 0, -15, 0, 0, 0, 0, -7, 0, 0, 0, 0, -9, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 13, 0, 0, 0, 0, 0, -3, 0,
    0, 0, 0, -11, 0, 0, 0, 0, -7, 0, 0, 0, 0, -13, 0, 0, 0, 0, 11, 0, 0, 0, 0, -9, 0, 0, 0, 0, 0, 1, 0, 0,
    0, 0, 0, -15, 0, 0, 0, 0, 1, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 13, 0, 0, 0,
    0, 0, 0, 11, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0, 0, -9, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 7,
    0, 0, 0, 0, 0, -15, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0, 15, 0, 0, 0, 0, 15, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
]

HEADER = """# Test vectors for scalar25519. packages/vx_crypto/tests/vectors/scalar25519.py made this file.
# Sources:
# - RFC 8032 sections 5.1 and 5.1.5.
# - Go standard library at commit d8a24c1c9c55 (BSD-3-Clause, Copyright The Go Authors),
#   crypto/internal/fips140/edwards25519/scalar_test.go.
# - Python exact integer arithmetic (seed 20260401) for modular reduction, scalar arithmetic,
#   signed radix-16 digits and width-w non-adjacent form.
# Formats: C <0|1> <32B>, U <64B> <32B>, K <32B> <32B>,
#          M <a> <b> <c> <a*b+c> <a+b> <a-b> <-a> <a*b>, R <32B> <64 digits>, N <w> <32B> <256 digits>."""


def main():
    # Cross-check Go's libsodium.js clamping outputs with RFC 8032 point multiplication.
    for inp_hex, want_pt in GO_CLAMP_VECTORS:
        s_bytes = clamp_scalar(bytes.fromhex(inp_hex))
        s_int = int.from_bytes(s_bytes, "little")
        got_pt = point_encode(point_base_mult(s_int))
        assert got_pt == want_pt, (inp_hex, got_pt, want_pt)

    # Cross-check our NAF implementation against Go's TestScalarNonAdjacentForm vector.
    assert naf(GO_NAF_SCALAR, 5) == GO_NAF_W5

    rng = random.Random(20260401)
    print(HEADER)

    # 1. Canonical check vectors (C): edge cases around 0, 2^252, L, 2^253, 2^256 and word boundaries.
    l_words = [int.from_bytes(L.to_bytes(32, "little")[i:i + 8], "little") for i in range(0, 32, 8)]
    canonical_cases = [
        0,
        1,
        2,
        2**64 - 1,
        2**64,
        2**128 - 1,
        2**128,
        2**192,
        2**252 - 1,
        2**252,
        2**252 + 1,
        L - 2,
        L - 1,
        L,
        L + 1,
        # Go's TestScalarSetCanonicalBytes non-canonical cases:
        (L - 1) + (1 << 248),
        (L - 1) | (1 << 255),
        2**253 - 1,
        2**253,
        2**255 - 1,
        2**255,
        2**256 - 1,
        # Word-boundary borrow cases for is_reduced:
        # Word 0 smaller than L0, word 1 equal, word 2 equal, word 3 equal -> < L (valid)
        L - 2,
        # Word 0 larger than L0, word 1 smaller than L1, word 2/3 equal -> < L (valid)
        (l_words[0] + 1) + ((l_words[1] - 1) << 64) + (l_words[3] << 192),
        # Word 0 = 0, word 1 = L1 + 1, word 2 = 0, word 3 = L3 -> > L (invalid)
        ((l_words[1] + 1) << 64) + (l_words[3] << 192),
        # Word 0 = 0, word 1 = 0, word 2 = 1, word 3 = L3 -> > L (invalid)
        (1 << 128) + (l_words[3] << 192),
        # Word 0 = 2^64-1, word 1 = 2^64-1, word 2 = 2^64-1, word 3 = L3 - 1 -> < L (valid)
        (1 << 192) - 1 + ((l_words[3] - 1) << 192),
        # Word 0 = 0, word 1 = 0, word 2 = 0, word 3 = L3 + 1 -> > L (invalid)
        (l_words[3] + 1) << 192,
        # Word 0 = 2^64-1, word 1 = L1, word 2 = 0, word 3 = L3 -> > L (invalid)
        (2**64 - 1) + (l_words[1] << 64) + (l_words[3] << 192),
        # Word 0 = L0 - 1, word 1 = L1, word 2 = 1, word 3 = L3 -> > L (invalid)
        (l_words[0] - 1) + (l_words[1] << 64) + (1 << 128) + (l_words[3] << 192),
    ]
    # Add random canonical and non-canonical 32-byte values.
    for _ in range(40):
        canonical_cases.append(rng.randrange(0, L))
    for _ in range(20):
        canonical_cases.append(rng.randrange(L, 2**256))
    for x in canonical_cases:
        valid = 1 if x < L else 0
        print(f"C {valid} {x.to_bytes(32, 'little').hex()}")

    # 2. Uniform reduction vectors (U): 64-byte inputs -> x mod L.
    uniform_cases = [
        0,
        1,
        L - 2,
        L - 1,
        L,
        L + 1,
        2 * L - 1,
        2 * L,
        2 * L + 1,
        2**252 - 1,
        2**252,
        2**253 - 1,
        2**256 - 1,
        2**256,
        2**384 - 1,
        2**511,
        2**512 - 1,
        (2**512 - 1) - (L - 1),
    ]
    # Single-bit powers of two across the 512-bit input to test every limb and shift in ScReduce.
    for bit in [0, 7, 8, 20, 21, 41, 42, 63, 64, 127, 128, 189, 231, 251, 252, 255, 256, 315, 378, 441, 483, 504, 511]:
        uniform_cases.append(1 << bit)
    # High-limb inputs whose residue mod L is near 0 or L - 1, to exercise the final
    # centered and non-negative carry boundaries of reduce_24_limbs.
    for target_mod in (0, 1, L - 2, L - 1):
        for base in (
            ((1 << 24) - 1) << (23 * 21),
            ((1 << 21) - 1) << (17 * 21),
            (((1 << 24) - 1) << (23 * 21)) | (((1 << 21) - 1) << (17 * 21)),
        ):
            rem = (target_mod - base) % L
            x = base + rem
            if x < (1 << 512):
                uniform_cases.append(x)
    for _ in range(60):
        uniform_cases.append(rng.randrange(0, 2**512))
    for x in uniform_cases:
        inp = x.to_bytes(64, "little").hex()
        exp = (x % L).to_bytes(32, "little").hex()
        print(f"U {inp} {exp}")

    # 3. Clamping vectors (K): Go's 3 vectors plus bit-level edge cases and random inputs.
    clamp_inputs = [bytes.fromhex(h) for h, _ in GO_CLAMP_VECTORS]
    clamp_inputs.extend([
        bytes([0x07] + [0] * 31),                    # only low 3 bits set (all cleared)
        bytes([0x08] + [0] * 31),                    # bit 3 set (preserved)
        bytes([0xff] + [0] * 30 + [0x80]),           # top bit set (cleared), bit 6 set
        bytes([0x00] * 31 + [0x3f]),                 # bits 0..5 of byte 31 set (preserved)
        bytes([0x00] * 31 + [0xc0]),                 # bits 6,7 of byte 31 set -> 0x40
        bytes([0x55] * 32),
        bytes([0xaa] * 32),
        (L - 1).to_bytes(32, "little"),
        L.to_bytes(32, "little"),
    ])
    for _ in range(25):
        clamp_inputs.append(rng.randbytes(32))
    for inp in clamp_inputs:
        print(f"K {inp.hex()} {clamp_scalar(inp).hex()}")

    # 4. Arithmetic vectors (M): edge triples plus seeded random triples.
    edge_scalars = [
        0,
        1,
        2,
        L - 2,
        L - 1,
        2**252 - 1,
        2**252,
        int.from_bytes(GO_NAF_SCALAR, "little"),
        (1 << 125) - 1,
        (1 << 252) + (1 << 124) - 1,
    ]
    arith_triples = [
        (0, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (L - 1, L - 1, L - 1),
        (L - 1, L - 1, 0),
        (L - 1, 1, 1),
        (L - 1, 2, 1),
        (2**252, 2**252, 2**252),
        (2**252 - 1, 2**252 - 1, 2**252 - 1),
        (2**252, L - 1, 2**252 - 1),
    ]
    for i in range(len(edge_scalars)):
        a = edge_scalars[i]
        b = edge_scalars[(i + 3) % len(edge_scalars)]
        c = edge_scalars[(i + 5) % len(edge_scalars)]
        arith_triples.append((a, b, c))
    for _ in range(60):
        arith_triples.append((rng.randrange(0, L), rng.randrange(0, L), rng.randrange(0, L)))
    for a, b, c in arith_triples:
        ma = (a * b + c) % L
        ad = (a + b) % L
        sb = (a - b) % L
        ng = (-a) % L
        ml = (a * b) % L
        parts = [v.to_bytes(32, "little").hex() for v in (a, b, c, ma, ad, sb, ng, ml)]
        print("M " + " ".join(parts))

    # 5. Signed radix-16 vectors (R): edge cases and random canonical scalars.
    r16_scalars = [
        0,
        1,
        7,
        8,
        15,
        16,
        L - 1,
        2**252 - 1,
        2**252,
        int.from_bytes(bytes([0x88] * 31 + [0x08]), "little"),
        int.from_bytes(bytes([0x77] * 31 + [0x07]), "little"),
        int.from_bytes(bytes([0xff] * 31 + [0x0f]), "little"),
        int.from_bytes(GO_NAF_SCALAR, "little"),
    ]
    for _ in range(25):
        r16_scalars.append(rng.randrange(0, L))
    for x in r16_scalars:
        b = x.to_bytes(32, "little")
        digs = ",".join(str(d) for d in signed_radix16(b))
        print(f"R {b.hex()} {digs}")

    # 6. NAF vectors (N): Go's scalar with w=5 first, then all w in 2..=8 on edge and random scalars.
    naf_cases = [(5, GO_NAF_SCALAR)]
    for w in range(2, 9):
        naf_cases.append((w, (0).to_bytes(32, "little")))
        naf_cases.append((w, (1).to_bytes(32, "little")))
        naf_cases.append((w, (L - 1).to_bytes(32, "little")))
        naf_cases.append((w, (2**255 - 1).to_bytes(32, "little")))
        naf_cases.append((w, bytes([0x55] * 31 + [0x55])))
        naf_cases.append((w, bytes([0xaa] * 31 + [0x2a])))
        naf_cases.append((w, GO_NAF_SCALAR))
        for _ in range(3):
            raw = bytearray(rng.randbytes(32))
            raw[31] &= 0x7f
            naf_cases.append((w, bytes(raw)))
    for w, b in naf_cases:
        digs = ",".join(str(d) for d in naf(b, w))
        print(f"N {w} {b.hex()} {digs}")


if __name__ == "__main__":
    main()
