#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors for edwards25519 as text records that
tests/frontend/pass/packages/vx_crypto_edwards25519.vx reads from stdin.

Usage:
  edwards25519.py > edwards25519.txt

Sources:
- RFC 8032, sections 5.1 (curve parameters, basepoint B, point encoding) and 6 (affine curve
  formulas used here as an independent Python exact-integer oracle).
- Go standard library at commit d8a24c1c9c55 (BSD-3-Clause, Copyright The Go Authors),
  crypto/internal/fips140/edwards25519/edwards25519_test.go (TestGenerator,
  TestInvalidEncodings, TestNonCanonicalPoints), scalarmult_test.go (dalekScalar,
  dalekScalarBasepoint) and tables_test.go (TestProjLookupTable, TestNafLookupTable5).

Record formats (one per line, 32-byte hex in lowercase little-endian):
  G <B_hex> <2B_hex> <Lminus1_hex>
      Generator encoding, 2*B, and scalar L - 1.
  I <bad_point_hex>
      Invalid 32-byte point encoding (must return PointError::NotOnCurve).
  N <non_canonical_hex> <canonical_hex> <plus_B_hex>
      Non-canonical point encoding accepted by Go SetBytes, its canonical re-encoding, and P + B.
  A <P_hex> <Q_hex> <add_hex> <sub_hex> <negP_hex> <add_plus_B_hex> <sub_plus_B_hex> <negP_plus_B_hex>
      Group operations on P and Q, plus checks with +B to verify the T coordinate.
  D <dalek_scalar_hex> <dalek_basepoint_hex> <dalek_plus_B_hex> <P_hex> <dalekP_plus_dalekB_hex>
      Dalek vectors from Go scalarmult_test.go.
  S <scalar_hex> <P_hex> <sP_hex> <sP_plus_B_hex> <sB_hex>
      Single scalar multiplication [s]P, [s]P + B, and [s]B.
  V <a_hex> <P_hex> <b_hex> <aP_plus_bB_hex> <res_plus_B_hex>
      Double scalar multiplication [a]P + [b]B and ([a]P + [b]B) + B.
  T <x_hex> <y_hex> <xB_hex> <yB_hex> <xyB_hex>
      Distributivity pairs: [x]B + [y]B == [x + y mod L]B.
"""
import random

# RFC 8032 section 5.1 constants.
P = (1 << 255) - 19
L = (1 << 252) + 27742317777372353535851937790883648493
D = (-121665 * pow(121666, P - 2, P)) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)

BX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
BY = (4 * pow(5, P - 2, P)) % P
B = (BX, BY)
IDENTITY = (0, 1)


def on_curve(pt):
    x, y = pt
    return (-x * x + y * y) % P == (1 + D * x * x * y * y) % P


def affine_add(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    t = (D * x1 * x2 * y1 * y2) % P
    x3 = ((x1 * y2 + x2 * y1) * pow((1 + t) % P, P - 2, P)) % P
    y3 = ((y1 * y2 + x1 * x2) * pow((1 - t) % P, P - 2, P)) % P
    return (x3, y3)


def affine_neg(pt):
    x, y = pt
    return ((-x) % P, y)


def affine_sub(p1, p2):
    return affine_add(p1, affine_neg(p2))


def affine_scalarmult(s, pt):
    assert s >= 0
    res = IDENTITY
    addend = pt
    while s > 0:
        if s & 1:
            res = affine_add(res, addend)
        addend = affine_add(addend, addend)
        s >>= 1
    return res


def point_encode(pt):
    x, y = pt
    b = bytearray(y.to_bytes(32, "little"))
    if x & 1:
        b[31] |= 0x80
    return bytes(b).hex()


def recover_x(y_mod_p, sign_bit):
    """RFC 8032 section 5.1.3 x recovery (accepting non-canonical y and x=0 with sign=1)."""
    y2 = (y_mod_p * y_mod_p) % P
    u = (y2 - 1) % P
    v = (D * y2 + 1) % P
    x2 = (u * pow(v, P - 2, P)) % P
    if x2 == 0:
        return 0
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P != 0:
        x = (x * SQRT_M1) % P
    if (x * x - x2) % P != 0:
        return None
    if (x & 1) != sign_bit:
        x = (-x) % P
    return x


def point_decode_go(hex_str):
    raw = bytes.fromhex(hex_str)
    assert len(raw) == 32
    sign = raw[31] >> 7
    y_val = int.from_bytes(raw, "little") & ((1 << 255) - 1)
    y = y_val % P
    x = recover_x(y, sign)
    if x is None:
        return None
    assert on_curve((x, y))
    return (x, y)


def scalar_hex(s):
    assert 0 <= s < L
    return s.to_bytes(32, "little").hex()


def raw_scalar_hex(s):
    assert 0 <= s < (1 << 255)
    return s.to_bytes(32, "little").hex()


def fe_to_tight_limbs(x):
    x %= P
    shifts = [0, 26, 51, 77, 102, 128, 153, 179, 204, 230]
    widths = [26, 25, 26, 25, 26, 25, 26, 25, 26, 25]
    limbs = [(x >> sh) & ((1 << w) - 1) for sh, w in zip(shifts, widths)]
    assert sum(l << sh for l, sh in zip(limbs, shifts)) == x
    return limbs


# C2SP CCTV ed25519 low-order point encodings and their non-canonical forms,
# from the README of C2SP/CCTV ed25519 at b88c4b206254.
# Go's SetBytes accepts every one of these 14 encodings and canonicalizes it.
CCTV_LOW_ORDER_ENCODINGS = [
    # order 4
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "0000000000000000000000000000000000000000000000000000000000000000", 4),
    ("edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
     "0000000000000000000000000000000000000000000000000000000000000000", 4),
    ("0000000000000000000000000000000000000000000000000000000000000080",
     "0000000000000000000000000000000000000000000000000000000000000080", 4),
    ("edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
     "0000000000000000000000000000000000000000000000000000000000000080", 4),
    # order 1 (identity)
    ("0100000000000000000000000000000000000000000000000000000000000000",
     "0100000000000000000000000000000000000000000000000000000000000000", 1),
    ("0100000000000000000000000000000000000000000000000000000000000080",
     "0100000000000000000000000000000000000000000000000000000000000000", 1),
    ("eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
     "0100000000000000000000000000000000000000000000000000000000000000", 1),
    ("eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
     "0100000000000000000000000000000000000000000000000000000000000000", 1),
    # order 8 (all four points)
    ("26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
     "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05", 8),
    ("26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
     "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85", 8),
    ("c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
     "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a", 8),
    ("c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
     "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa", 8),
    # order 2
    ("ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
     "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f", 2),
    ("ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
     "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f", 2),
]


# Go scalarmult_test.go: dalekScalar and dalekScalarBasepoint.
DALEK_SCALAR_BYTES = bytes([
    219, 106, 114, 9, 174, 249, 155, 89, 69, 203, 201, 93, 92, 116, 234, 187,
    78, 115, 103, 172, 182, 98, 62, 103, 187, 136, 13, 100, 248, 110, 12, 4,
])
DALEK_SCALAR = int.from_bytes(DALEK_SCALAR_BYTES, "little")
DALEK_BASEPOINT_BYTES = bytes([
    0xF4, 0xEF, 0x7C, 0x0A, 0x34, 0x55, 0x7B, 0x9F,
    0x72, 0x3B, 0xB6, 0x1E, 0xF9, 0x46, 0x09, 0x91,
    0x1C, 0xB9, 0xC0, 0x6C, 0x17, 0x28, 0x2D, 0x8B,
    0x43, 0x2B, 0x05, 0x18, 0x6A, 0x54, 0x3E, 0x48,
])

# Go edwards25519_test.go: TestNonCanonicalPoints (all 23 entries).
GO_NON_CANONICAL = [
    (
        "y=1,sign-",
        "0100000000000000000000000000000000000000000000000000000000000080",
        "0100000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+1,sign-",
        "eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0100000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p-1,sign-",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
    ),
    (
        "y=p,sign+",
        "edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0000000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p,sign-",
        "edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0000000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+1,sign+",
        "eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0100000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+3,sign+",
        "f0ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0300000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+3,sign-",
        "f0ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0300000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+4,sign+",
        "f1ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0400000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+4,sign-",
        "f1ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0400000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+5,sign+",
        "f2ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0500000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+5,sign-",
        "f2ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0500000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+6,sign+",
        "f3ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0600000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+6,sign-",
        "f3ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0600000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+9,sign+",
        "f6ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0900000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+9,sign-",
        "f6ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0900000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+10,sign+",
        "f7ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0a00000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+10,sign-",
        "f7ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0a00000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+14,sign+",
        "fbffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0e00000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+14,sign-",
        "fbffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0e00000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+15,sign+",
        "fcffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0f00000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+15,sign-",
        "fcffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "0f00000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+16,sign+",
        "fdffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "1000000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+16,sign-",
        "fdffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "1000000000000000000000000000000000000000000000000000000000000080",
    ),
    (
        "y=p+18,sign+",
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "1200000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "y=p+18,sign-",
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "1200000000000000000000000000000000000000000000000000000000000080",
    ),
]


def main():
    assert (D * 121666) % P == (-121665) % P
    assert on_curve(B)
    assert on_curve(IDENTITY)
    assert affine_scalarmult(L, B) == IDENTITY
    # Cross-check limb literals embedded in packages/vx_crypto/edwards25519.vx.
    assert fe_to_tight_limbs(D) == [
        0x35978a3, 0x0d37284, 0x3156ebd, 0x06a0a0e, 0x001c029,
        0x179e898, 0x3a03cbb, 0x1ce7198, 0x2e2b6ff, 0x1480db3,
    ]
    assert fe_to_tight_limbs((2 * D) % P) == [
        0x2b2f159, 0x1a6e509, 0x22add7a, 0x0d4141d, 0x0038052,
        0x0f3d130, 0x3407977, 0x19ce331, 0x1c56dff, 0x0901b67,
    ]
    assert fe_to_tight_limbs(BX) == [
        0x325d51a, 0x18b5823, 0x0f6592a, 0x104a92d, 0x1a4b31d,
        0x1d6dc5c, 0x27118fe, 0x07fd814, 0x13cd6e5, 0x085a4db,
    ]
    assert fe_to_tight_limbs(BY) == [
        0x2666658, 0x1999999, 0x0cccccc, 0x1333333, 0x1999999,
        0x0666666, 0x3333333, 0x0cccccc, 0x2666666, 0x1999999,
    ]
    assert fe_to_tight_limbs((BX * BY) % P) == [
        0x1b7dda3, 0x1a2ace9, 0x25eadbb, 0x003ba8a, 0x083c27e,
        0x0abe37d, 0x1274732, 0x0ccacdd, 0x0fd78b7, 0x19e1d7c,
    ]
    dalek_pt = affine_scalarmult(DALEK_SCALAR, B)
    assert bytes.fromhex(point_encode(dalek_pt)) == DALEK_BASEPOINT_BYTES

    rng = random.Random(202625519)

    print("# Test vectors for vx_crypto::edwards25519.")
    print("# Generated by packages/vx_crypto/tests/vectors/edwards25519.py (fixed seed 202625519).")
    print("# Oracle: Python exact-integer affine edwards25519 arithmetic (RFC 8032 section 6).")
    print("# Fixed vectors from Go stdlib d8a24c1c9c55 (BSD-3-Clause),")
    print("# crypto/internal/fips140/edwards25519/{edwards25519,scalarmult,tables}_test.go,")
    print("# and C2SP CCTV ed25519/README.md (low-order point encodings).")

    # G: Generator checks (TestGenerator, TestAddSubNegOnBasePoint).
    two_b = affine_add(B, B)
    print(f"G {point_encode(B)} {point_encode(two_b)} {scalar_hex(L - 1)}")

    # I: Invalid encodings (TestInvalidEncodings).
    # First entry is Go's exact TestInvalidEncodings vector (y = p + 2, sign+).
    invalid_ys = [
        P + 2, P + 7, P + 8, P + 11, P + 12, P + 13, P + 17,
        2, 7, 8, 11, 12, 13, 17,
    ]
    for y_val in invalid_ys:
        for sign in (0, 1):
            raw = bytearray(y_val.to_bytes(32, "little"))
            if sign:
                raw[31] |= 0x80
            h = bytes(raw).hex()
            assert point_decode_go(h) is None
            print(f"I {h}")

    # N: All 26 entries of Go's TestNonCanonicalPoints, plus all 14 CCTV low-order point
    # encodings (canonical and non-canonical, both sign bits) accepted by Go's SetBytes.
    for _name, enc, canon in GO_NON_CANONICAL:
        pt = point_decode_go(enc)
        assert pt is not None
        assert point_encode(pt) == canon
        pt_plus_b = affine_add(pt, B)
        print(f"N {enc} {canon} {point_encode(pt_plus_b)}")

    for enc, canon, order in CCTV_LOW_ORDER_ENCODINGS:
        pt = point_decode_go(enc)
        assert pt is not None
        assert point_encode(pt) == canon
        assert affine_scalarmult(order, pt) == IDENTITY
        if order > 1:
            assert affine_scalarmult(order // 2, pt) != IDENTITY
        pt_plus_b = affine_add(pt, B)
        print(f"N {enc} {canon} {point_encode(pt_plus_b)}")

    # D: Dalek vectors (TestScalarMultVsDalek, TestBaseMultVsDalek, TestVarTimeDoubleBaseMultVsDalek).
    alt_p = affine_scalarmult(7, B)
    dalek_double = affine_add(affine_scalarmult(DALEK_SCALAR, alt_p), dalek_pt)
    print(
        f"D {DALEK_SCALAR_BYTES.hex()} {DALEK_BASEPOINT_BYTES.hex()} "
        f"{point_encode(affine_add(dalek_pt, B))} {point_encode(alt_p)} "
        f"{point_encode(dalek_double)}"
    )

    # A: Group operations (add, sub, neg) on edge cases, low-order points and random pairs.
    # Low-order points: identity (0, 1), order-2 (0, p - 1), and order-4 (sqrt(-1), 0).
    order2 = (0, P - 1)
    order4 = (SQRT_M1, 0)
    assert on_curve(order2) and on_curve(order4)
    assert affine_add(order2, order2) == IDENTITY
    assert affine_add(order4, order4) == order2

    group_pairs = [
        (IDENTITY, IDENTITY),
        (IDENTITY, B),
        (B, IDENTITY),
        (B, B),
        (B, affine_neg(B)),
        (order2, B),
        (order4, B),
        (order4, order4),
        (order4, affine_neg(order4)),
        (dalek_pt, B),
        (dalek_pt, dalek_pt),
    ]
    for _ in range(25):
        p = affine_scalarmult(rng.randrange(L), B)
        q = affine_scalarmult(rng.randrange(L), B)
        if rng.randrange(2):
            p = affine_add(p, order4)
        if rng.randrange(2):
            q = affine_add(q, order2)
        group_pairs.append((p, q))

    for p, q in group_pairs:
        s_add = affine_add(p, q)
        s_sub = affine_sub(p, q)
        s_neg = affine_neg(p)
        print(
            f"A {point_encode(p)} {point_encode(q)} "
            f"{point_encode(s_add)} {point_encode(s_sub)} {point_encode(s_neg)} "
            f"{point_encode(affine_add(s_add, B))} {point_encode(affine_add(s_sub, B))} "
            f"{point_encode(affine_add(s_neg, B))}"
        )

    # S: Scalar multiplications covering small scalars 0..31 (exercises every signed radix-16
    # digit -8..7 and every ProjLookupTable slot), L-1, and 32 seeded random scalars (matching
    # Go's quickCheckConfig(32) for TestScalarMultNonIdentityPoint and TestScalarMultMatchesBaseMult).
    small_scalars = list(range(32)) + [L - 1, L - 2, L - 16, (1 << 128) - 1, (1 << 252) - 1]
    for idx, s in enumerate(small_scalars):
        p = B if idx % 2 == 0 else affine_add(affine_scalarmult(idx + 3, B), order4)
        sp = affine_scalarmult(s, p)
        sb = affine_scalarmult(s, B)
        print(
            f"S {scalar_hex(s)} {point_encode(p)} {point_encode(sp)} "
            f"{point_encode(affine_add(sp, B))} {point_encode(sb)}"
        )

    for _ in range(32):
        s = rng.randrange(L)
        p = affine_scalarmult(rng.randrange(1, L), B)
        sp = affine_scalarmult(s, p)
        sb = affine_scalarmult(s, B)
        print(
            f"S {scalar_hex(s)} {point_encode(p)} {point_encode(sp)} "
            f"{point_encode(affine_add(sp, B))} {point_encode(sb)}"
        )

    # Torsion and mixed points for S and V: identity, order-2, both order-4, all four order-8,
    # and B + order-8.
    order4_a = point_decode_go("0000000000000000000000000000000000000000000000000000000000000000")
    order4_b = point_decode_go("0000000000000000000000000000000000000000000000000000000000000080")
    order8_pts = [
        point_decode_go("26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05"),
        point_decode_go("26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85"),
        point_decode_go("c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a"),
        point_decode_go("c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa"),
    ]
    torsion_points = [
        IDENTITY,
        order2,
        order4_a,
        order4_b,
        order8_pts[0],
        order8_pts[1],
        order8_pts[2],
        order8_pts[3],
        affine_add(B, order8_pts[0]),
    ]
    for idx, pt in enumerate(torsion_points):
        # Scalar not a multiple of L (and not a multiple of 8), and scalar that is a multiple of 8.
        s_non8 = (rng.randrange(1, L) & ~7) | ((idx % 7) + 1)
        if s_non8 >= L:
            s_non8 = 3 + 2 * idx
        s_mul8 = ((rng.randrange(1, L // 8)) * 8)
        for s in (s_non8, s_mul8):
            sp = affine_scalarmult(s, pt)
            sb = affine_scalarmult(s, B)
            print(
                f"S {scalar_hex(s)} {point_encode(pt)} {point_encode(sp)} "
                f"{point_encode(affine_add(sp, B))} {point_encode(sb)}"
            )

    # V: Variable-time double scalar base mult covering all odd width-5 NAF digits
    # {+-1, +-3, +-5, +-7, +-9, +-11, +-13, +-15} in both a and b slots, edge cases,
    # and 32 seeded random pairs (matching Go's TestVarTimeDoubleBaseMultMatchesBaseMult).
    naf_scalars = [
        (0, 0),
        (1, 0), (3, 0), (5, 0), (7, 0), (9, 0), (11, 0), (13, 0), (15, 0),
        (17, 0), (19, 0), (21, 0), (23, 0), (25, 0), (27, 0), (29, 0), (31, 0),
        (0, 1), (0, 3), (0, 5), (0, 7), (0, 9), (0, 11), (0, 13), (0, 15),
        (0, 17), (0, 19), (0, 21), (0, 23), (0, 25), (0, 27), (0, 29), (0, 31),
        (9, 11), (7, 13), (L - 1, 1), (1, L - 1), (L - 1, L - 1),
    ]
    for idx, (a, b) in enumerate(naf_scalars):
        p = B if idx < 17 and idx % 3 == 0 else affine_scalarmult(idx + 5, B)
        res = affine_add(affine_scalarmult(a, p), affine_scalarmult(b, B))
        print(
            f"V {scalar_hex(a)} {point_encode(p)} {scalar_hex(b)} "
            f"{point_encode(res)} {point_encode(affine_add(res, B))}"
        )

    for _ in range(32):
        a = rng.randrange(L)
        b = rng.randrange(L)
        p = B if rng.randrange(2) == 0 else affine_scalarmult(rng.randrange(1, L), B)
        res = affine_add(affine_scalarmult(a, p), affine_scalarmult(b, B))
        print(
            f"V {scalar_hex(a)} {point_encode(p)} {scalar_hex(b)} "
            f"{point_encode(res)} {point_encode(affine_add(res, B))}"
        )

    # V records with large scalars in {2^255 - 1, 2^254, 2^253, L, L + 1} so bits 253..255 are exercised.
    large_scalars = [(1 << 255) - 1, 1 << 254, 1 << 253, L, L + 1]
    alt_q = affine_scalarmult(11, B)
    for idx, big in enumerate(large_scalars):
        small_other = 1 + 2 * idx
        res_a = affine_add(affine_scalarmult(big, alt_q), affine_scalarmult(small_other, B))
        print(
            f"V {raw_scalar_hex(big)} {point_encode(alt_q)} {raw_scalar_hex(small_other)} "
            f"{point_encode(res_a)} {point_encode(affine_add(res_a, B))}"
        )
        res_b = affine_add(affine_scalarmult(small_other, alt_q), affine_scalarmult(big, B))
        print(
            f"V {raw_scalar_hex(small_other)} {point_encode(alt_q)} {raw_scalar_hex(big)} "
            f"{point_encode(res_b)} {point_encode(affine_add(res_b, B))}"
        )

    # V records with torsion and mixed points (identity, order-2, order-4, order-8, B + order-8),
    # with scalars not multiples of L and scalars that are multiples of 8.
    for idx, pt in enumerate(torsion_points):
        a_non8 = (rng.randrange(1, L) & ~7) | ((idx % 7) + 1)
        if a_non8 >= L:
            a_non8 = 5 + 2 * idx
        b_other = rng.randrange(1, L)
        a_mul8 = rng.randrange(1, L // 8) * 8
        b_mul8 = 0 if idx == 0 else rng.randrange(1, L // 8) * 8
        for a_val, b_val in ((a_non8, b_other), (a_mul8, b_mul8)):
            res = affine_add(affine_scalarmult(a_val, pt), affine_scalarmult(b_val, B))
            print(
                f"V {scalar_hex(a_val)} {point_encode(pt)} {scalar_hex(b_val)} "
                f"{point_encode(res)} {point_encode(affine_add(res, B))}"
            )

    # T: Distributivity pairs (32 seeded random pairs, Go's TestScalarMultDistributesOverAdd).
    for _ in range(32):
        x = rng.randrange(L)
        y = rng.randrange(L)
        xy = (x + y) % L
        print(
            f"T {scalar_hex(x)} {scalar_hex(y)} "
            f"{point_encode(affine_scalarmult(x, B))} "
            f"{point_encode(affine_scalarmult(y, B))} "
            f"{point_encode(affine_scalarmult(xy, B))}"
        )


if __name__ == "__main__":
    main()
