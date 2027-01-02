#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes packages/vx_crypto/tests/vectors/field25519.txt for
tests/frontend/pass/packages/vx_crypto_field25519.vx.

Usage: python3 -I field25519.py > field25519.txt

Sources:
- Exact-integer Python arithmetic in this script for GF(2^255 - 19).
- draft-irtf-cfrg-ristretto255-decaf448-00, Appendix A.4 (SQRT_RATIO_M1).

SHAKE-256 of labeled strings supplies the pseudo-random inputs. Edge inputs
come from the field modulus p = 2^255 - 19 and the 10-limb radix bounds.

Record format (one record per line, lowercase hex bytes, decimal integers):
  C <id> <zero> <one> <neg_one> <sqrt_m1>
  P <id> <a> <b> <a_canon> <b_canon>
  E <id> <in_bytes> <canon>
  U <id> <a> <canon> <neg> <sq> <inv> <pow22523> <abs> <is_neg>
  B <id> <a> <b> <add> <sub> <mul> <diff_sq>
  D <id> <a> <b> <c> <add_dist> <sub_dist>
  N <id> <a> <n> <out>
  R <id> <u> <v> <was_square> <r>
  S <id> <u> <v> <was_square> <r>
  L <id> <l0> ... <l9> <canon> <sq> <mul_max>
  Q <id> <base>
"""
import hashlib
import sys

P = (1 << 255) - 19
MASK_255 = (1 << 255) - 1
BIT_255 = 1 << 255
SQRT_M1 = pow(2, (P - 1) // 4, P)

LIMB_SHIFTS = (0, 26, 51, 77, 102, 128, 153, 179, 204, 230)
TIGHT_BOUNDS = tuple(0x4000000 if i % 2 == 0 else 0x2000000 for i in range(10))
LOOSE_BOUNDS = tuple(0xC000000 if i % 2 == 0 else 0x6000000 for i in range(10))

# Test vectors from draft-irtf-cfrg-ristretto255-decaf448-00, Appendix A.4.
RISTRETTO_SQRT_RATIO = [
    (
        "ristretto:A.4#1",
        "00" * 32,
        "00" * 32,
        1,
        "00" * 32,
    ),
    (
        "ristretto:A.4#2",
        "00" * 32,
        "01" + "00" * 31,
        1,
        "00" * 32,
    ),
    (
        "ristretto:A.4#3",
        "01" + "00" * 31,
        "00" * 32,
        0,
        "00" * 32,
    ),
    (
        "ristretto:A.4#4",
        "02" + "00" * 31,
        "01" + "00" * 31,
        0,
        "3c5ff1b5d8e4113b871bd052f9e7bcd0582804c266ffb2d4f4203eb07fdb7c54",
    ),
    (
        "ristretto:A.4#5",
        "04" + "00" * 31,
        "01" + "00" * 31,
        1,
        "02" + "00" * 31,
    ),
    (
        "ristretto:A.4#6",
        "01" + "00" * 31,
        "04" + "00" * 31,
        1,
        "f6ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff3f",
    ),
]


def shake(label, n):
    return hashlib.shake_256(("vx_crypto field25519 " + label).encode()).digest(n)


def int_to_le32(x):
    return x.to_bytes(32, "little")


def fe_from_bytes(b):
    assert len(b) == 32
    return (int.from_bytes(b, "little") & MASK_255) % P


def fe_to_hex(x):
    return (x % P).to_bytes(32, "little").hex()


def fe_neg(a):
    return (-a) % P


def fe_sq(a):
    return (a * a) % P


def fe_inv(a):
    a = a % P
    if a == 0:
        return 0
    return pow(a, P - 2, P)


def fe_pow22523(a):
    return pow(a % P, (P - 5) // 8, P)


def fe_is_neg(a):
    return (a % P) & 1


def fe_abs(a):
    x = a % P
    return (-x) % P if (x & 1) else x


def fe_sqrt_ratio(u, v):
    """Computes (was_square, r) directly from the GF(p) mathematical definition."""
    u = u % P
    v = v % P
    if u == 0:
        return (1, 0)
    if v == 0:
        return (0, 0)
    ratio = (u * pow(v, P - 2, P)) % P
    is_sq = 1 if pow(ratio, (P - 1) // 2, P) == 1 else 0
    target = ratio if is_sq else (ratio * SQRT_M1) % P
    r = pow(target, (P + 3) // 8, P)
    if (r * r) % P != target:
        r = (r * SQRT_M1) % P
    assert (r * r) % P == target
    if r & 1:
        r = P - r
    assert (r * r) % P == target
    assert (r & 1) == 0
    return (is_sq, r)


def fe_sqrt_ratio_class(u, v):
    """Classifies nonzero (u, v) by (u / v)^((p - 1) / 4) in {1, -1, i, -i}."""
    u = u % P
    v = v % P
    ratio = (u * pow(v, P - 2, P)) % P
    q = pow(ratio, (P - 1) // 4, P)
    if q == 1:
        return "plus_1"
    if q == P - 1:
        return "minus_1"
    if q == SQRT_M1:
        return "plus_i"
    if q == P - SQRT_M1:
        return "minus_i"
    raise AssertionError("unexpected fourth root of unity")


def limbs_to_fe(limbs):
    total = 0
    for i, val in enumerate(limbs):
        assert 0 <= val <= LOOSE_BOUNDS[i]
        total += val << LIMB_SHIFTS[i]
    return total % P


def build_select_swap():
    pairs = [
        (int_to_le32(0), int_to_le32(1)),
        (int_to_le32(0), int_to_le32(P - 1)),
        (int_to_le32(P - 1), int_to_le32(P - 2)),
        (int_to_le32(P), int_to_le32(P + 1)),
        (int_to_le32(MASK_255), int_to_le32((1 << 256) - 1)),
        (int_to_le32(SQRT_M1), int_to_le32(P - SQRT_M1)),
    ]
    for i in range(18):
        pairs.append((shake(f"select_swap {i} a", 32), shake(f"select_swap {i} b", 32)))
    out = []
    for idx, (ab, bb) in enumerate(pairs, 1):
        a = fe_from_bytes(ab)
        b = fe_from_bytes(bb)
        out.append(f"P vx:ss:{idx} {ab.hex()} {bb.hex()} {fe_to_hex(a)} {fe_to_hex(b)}")
    return out


def build_encoding():
    vals = [
        0,
        1,
        2,
        3,
        18,
        19,
        20,
        1 << 25,
        (1 << 26) - 1,
        1 << 26,
        (1 << 51) - 1,
        1 << 51,
        1 << 77,
        1 << 102,
        (1 << 128) - 1,
        1 << 128,
        1 << 153,
        1 << 179,
        1 << 204,
        1 << 230,
        (1 << 254) - 1,
        1 << 254,
        P - 2,
        P - 1,
    ]
    # Include all 19 non-canonical 255-bit integers from p to 2^255 - 1.
    for delta in range(19):
        vals.append(P + delta)
    # Include edge integers with bit 255 set.
    vals.extend([
        BIT_255,
        BIT_255 + 1,
        BIT_255 + P - 1,
        BIT_255 + P,
        BIT_255 + P + 1,
        BIT_255 + P + 17,
        (1 << 256) - 1,
    ])
    raw_list = [int_to_le32(v) for v in vals]
    for i in range(35):
        b = bytearray(shake(f"encoding low {i}", 32))
        b[31] &= 0x7F
        raw_list.append(bytes(b))
    for i in range(35):
        b = bytearray(shake(f"encoding high {i}", 32))
        b[31] |= 0x80
        raw_list.append(bytes(b))
    assert len(raw_list) == 120
    out = []
    for idx, raw in enumerate(raw_list, 1):
        canon = fe_from_bytes(raw)
        out.append(f"E vx:enc:{idx} {raw.hex()} {fe_to_hex(canon)}")
    return out


def build_unary():
    edges = [
        0,
        1,
        2,
        3,
        4,
        18,
        19,
        20,
        (P - 1) // 2,
        (P + 1) // 2,
        SQRT_M1,
        P - SQRT_M1,
        P - 19,
        P - 3,
        P - 2,
        P - 1,
        P,
        P + 1,
        MASK_255,
        (1 << 256) - 1,
        (1 << 26) - 1,
        1 << 51,
        1 << 128,
        1 << 230,
    ]
    raw_list = [int_to_le32(v) for v in edges]
    for i in range(24):
        b = bytearray(shake(f"unary plain {i}", 32))
        b[31] &= 0x7F
        raw_list.append(bytes(b))
    for i in range(12):
        b = bytearray(shake(f"unary high {i}", 32))
        b[31] |= 0x80
        raw_list.append(bytes(b))
    assert len(raw_list) == 60
    out = []
    for idx, raw in enumerate(raw_list, 1):
        a = fe_from_bytes(raw)
        inv = fe_inv(a)
        if a != 0:
            assert (a * inv) % P == 1
        out.append(
            f"U vx:un:{idx} {raw.hex()} {fe_to_hex(a)} {fe_to_hex(fe_neg(a))} "
            f"{fe_to_hex(fe_sq(a))} {fe_to_hex(inv)} {fe_to_hex(fe_pow22523(a))} "
            f"{fe_to_hex(fe_abs(a))} {fe_is_neg(a)}"
        )
    return out


def build_binary():
    edge_pairs = [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (0, P - 1),
        (P - 1, 0),
        (P - 1, 1),
        (1, P - 1),
        (P - 1, P - 1),
        (P - 2, P - 1),
        (P - 1, P - 2),
        (2, (P + 1) // 2),
        (SQRT_M1, SQRT_M1),
        (SQRT_M1, P - SQRT_M1),
        (P, P),
        (P, MASK_255),
        (MASK_255, MASK_255),
        (MASK_255, 1),
        (19, P - 19),
        ((1 << 26) - 1, (1 << 26) - 1),
        ((1 << 25) - 1, (1 << 25) - 1),
        ((1 << 128) - 1, (1 << 128) - 1),
        (1 << 230, 1 << 230),
        (1 << 254, 1 << 254),
    ]
    raw_pairs = [(int_to_le32(a), int_to_le32(b)) for a, b in edge_pairs]
    for i in range(56):
        raw_pairs.append((shake(f"binary {i} a", 32), shake(f"binary {i} b", 32)))
    assert len(raw_pairs) == 80
    out = []
    for idx, (ab, bb) in enumerate(raw_pairs, 1):
        a = fe_from_bytes(ab)
        b = fe_from_bytes(bb)
        add_v = (a + b) % P
        sub_v = (a - b) % P
        mul_v = (a * b) % P
        diff_sq = (add_v * sub_v) % P
        assert diff_sq == (a * a - b * b) % P
        out.append(
            f"B vx:bin:{idx} {ab.hex()} {bb.hex()} {fe_to_hex(add_v)} "
            f"{fe_to_hex(sub_v)} {fe_to_hex(mul_v)} {fe_to_hex(diff_sq)}"
        )
    return out


def build_distributivity():
    edge_triples = [
        (0, 0, 0),
        (0, 1, P - 1),
        (1, 0, P - 1),
        (1, 1, 1),
        (P - 1, P - 1, P - 1),
        (P - 1, 1, P - 1),
        (P - 2, P - 1, P - 3),
        (SQRT_M1, SQRT_M1, 1),
        (P, P + 1, MASK_255),
        (MASK_255, MASK_255, MASK_255),
        ((1 << 26) - 1, (1 << 51) - 1, (1 << 128) - 1),
        (2, (P - 1) // 2, (P + 1) // 2),
    ]
    raw_triples = [(int_to_le32(a), int_to_le32(b), int_to_le32(c)) for a, b, c in edge_triples]
    for i in range(28):
        raw_triples.append((
            shake(f"dist {i} a", 32),
            shake(f"dist {i} b", 32),
            shake(f"dist {i} c", 32),
        ))
    assert len(raw_triples) == 40
    out = []
    for idx, (ab, bb, cb) in enumerate(raw_triples, 1):
        a = fe_from_bytes(ab)
        b = fe_from_bytes(bb)
        c = fe_from_bytes(cb)
        add_dist = (a * (b + c)) % P
        sub_dist = (a * (b - c)) % P
        assert add_dist == (a * b + a * c) % P
        assert sub_dist == (a * b - a * c) % P
        out.append(
            f"D vx:dist:{idx} {ab.hex()} {bb.hex()} {cb.hex()} "
            f"{fe_to_hex(add_dist)} {fe_to_hex(sub_dist)}"
        )
    return out


def build_square_n():
    cases = [
        (int_to_le32(0), 0),
        (int_to_le32(1), 0),
        (int_to_le32(P - 1), 0),
        (int_to_le32(P), 0),
        (int_to_le32(0), 1),
        (int_to_le32(1), 1),
        (int_to_le32(P - 1), 1),
        (int_to_le32(SQRT_M1), 1),
        (int_to_le32(SQRT_M1), 2),
        (int_to_le32(2), 255),
    ]
    # Cover every exponent from 1 to 30 with SHAKE-256 bases.
    for n in range(1, 31):
        cases.append((shake(f"sqn small {n}", 32), n))
    # Cover mid-range exponents from 31 to 249.
    mid_ns = [
        31, 32, 33, 35, 40, 45, 50, 55, 60, 63,
        64, 65, 70, 75, 80, 85, 90, 95, 100, 105,
        110, 115, 120, 124, 125, 126, 127, 128, 129, 135,
        140, 145, 150, 155, 160, 165, 170, 175, 180, 185,
        190, 195, 200, 205, 210, 215, 220, 225, 230, 235,
        240, 244, 245, 246, 247, 248, 249,
    ]
    for n in mid_ns:
        cases.append((shake(f"sqn mid {n}", 32), n))
    # Cover exponents at and above 250.
    high_ns = [
        250, 250, 251, 251, 252, 252, 253, 253, 254, 254,
        255, 255, 256, 256, 257, 258, 260, 265, 270, 275,
        280, 290, 300,
    ]
    for idx, n in enumerate(high_ns):
        cases.append((shake(f"sqn high {idx} {n}", 32), n))
    assert len(cases) == 120
    out = []
    for idx, (ab, n) in enumerate(cases, 1):
        a = fe_from_bytes(ab)
        # Compute a^(2^n) mod p directly by repeated squaring modulo p.
        res = a
        for _ in range(n):
            res = (res * res) % P
        # Cross-check with Euler's theorem for nonzero a.
        if a != 0:
            exp = pow(2, n, P - 1)
            assert res == pow(a, exp, P)
        out.append(f"N vx:sqn:{idx} {ab.hex()} {n} {fe_to_hex(res)}")
    return out


def build_ristretto_sqrt_ratio():
    out = []
    for vid, u_hex, v_hex, want_sq, want_r in RISTRETTO_SQRT_RATIO:
        u = fe_from_bytes(bytes.fromhex(u_hex))
        v = fe_from_bytes(bytes.fromhex(v_hex))
        got_sq, got_r = fe_sqrt_ratio(u, v)
        assert got_sq == want_sq, vid
        assert fe_to_hex(got_r) == want_r, vid
        out.append(f"R {vid} {u_hex} {v_hex} {want_sq} {want_r}")
    return out


def build_sqrt_ratio():
    pairs = [
        # Zero numerator cases.
        (int_to_le32(0), int_to_le32(0)),
        (int_to_le32(0), int_to_le32(1)),
        (int_to_le32(0), int_to_le32(P - 1)),
        (int_to_le32(0), shake("sqrt u0 v", 32)),
        (int_to_le32(P), int_to_le32(1)),
        (int_to_le32(P), int_to_le32(P)),
        (int_to_le32(BIT_255), int_to_le32(5)),
        # Zero denominator with nonzero numerator cases.
        (int_to_le32(1), int_to_le32(0)),
        (int_to_le32(2), int_to_le32(0)),
        (int_to_le32(P - 1), int_to_le32(0)),
        (shake("sqrt v0 u", 32), int_to_le32(0)),
        (int_to_le32(3), int_to_le32(P)),
        (int_to_le32(MASK_255), int_to_le32(BIT_255 + P)),
        # Mathematical edge pairs covering all four fourth-root classes.
        (int_to_le32(1), int_to_le32(1)),
        (int_to_le32(9), int_to_le32(1)),
        (int_to_le32(P - 1), int_to_le32(1)),
        (int_to_le32(1), int_to_le32(P - 1)),
        (int_to_le32(P - 1), int_to_le32(P - 1)),
        (int_to_le32(P - 4), int_to_le32(1)),
        (int_to_le32(2), int_to_le32(1)),
        (int_to_le32(P - 2), int_to_le32(1)),
        (int_to_le32(1), int_to_le32(2)),
        (int_to_le32(1), int_to_le32(P - 2)),
        (int_to_le32(SQRT_M1), int_to_le32(1)),
        (int_to_le32(P - SQRT_M1), int_to_le32(1)),
        (int_to_le32(1), int_to_le32(SQRT_M1)),
        (int_to_le32(SQRT_M1), int_to_le32(SQRT_M1)),
        (int_to_le32(MASK_255), int_to_le32(P + 1)),
    ]
    # Collect 13 SHAKE-256 pairs in each of the four fourth-root classes (52 total).
    buckets = {"plus_1": [], "minus_1": [], "plus_i": [], "minus_i": []}
    counter = 0
    while any(len(v) < 13 for v in buckets.values()):
        ub = shake(f"sqrt pair {counter} u", 32)
        vb = shake(f"sqrt pair {counter} v", 32)
        counter += 1
        u = fe_from_bytes(ub)
        v = fe_from_bytes(vb)
        if u == 0 or v == 0:
            continue
        cls = fe_sqrt_ratio_class(u, v)
        if len(buckets[cls]) < 13:
            buckets[cls].append((ub, vb))
    for cls in ("plus_1", "minus_1", "plus_i", "minus_i"):
        pairs.extend(buckets[cls])
    assert len(pairs) == 80
    out = []
    for idx, (ub, vb) in enumerate(pairs, 1):
        u = fe_from_bytes(ub)
        v = fe_from_bytes(vb)
        was_sq, r = fe_sqrt_ratio(u, v)
        out.append(f"S vx:sr:{idx} {ub.hex()} {vb.hex()} {was_sq} {fe_to_hex(r)}")
    return out


def build_bounds():
    cases = [
        # All zeros.
        [0] * 10,
        # Every limb at mask max (2^26 - 1 or 2^25 - 1).
        [0x3FFFFFF if i % 2 == 0 else 0x1FFFFFF for i in range(10)],
        # Every limb at exact tight bound.
        list(TIGHT_BOUNDS),
        # Every limb at exact loose bound.
        list(LOOSE_BOUNDS),
        # Alternating tight and loose bounds.
        [TIGHT_BOUNDS[i] if i % 2 == 0 else LOOSE_BOUNDS[i] for i in range(10)],
        [LOOSE_BOUNDS[i] if i % 2 == 0 else TIGHT_BOUNDS[i] for i in range(10)],
        # Triggers carry into limb 2 reaching exact tight bound 0x4000000.
        [0x3FFFFFF, 0x1FFFFFF, 0x3FFFFFF, 0, 0, 0, 0, 0, 0, 0x2000000],
    ]
    # Single limb at loose bound, all others zero.
    for i in range(10):
        row = [0] * 10
        row[i] = LOOSE_BOUNDS[i]
        cases.append(row)
    # Single limb at tight bound, all others at mask max.
    for i in range(10):
        row = [0x3FFFFFF if j % 2 == 0 else 0x1FFFFFF for j in range(10)]
        row[i] = TIGHT_BOUNDS[i]
        cases.append(row)
    # Single limb one above tight bound, all others at loose bound minus 1.
    for i in range(10):
        row = [LOOSE_BOUNDS[j] - 1 for j in range(10)]
        row[i] = TIGHT_BOUNDS[i] + 1
        cases.append(row)
    # SHAKE-256 loose limb vectors.
    for k in range(8):
        raw = shake(f"bounds {k}", 40)
        row = []
        for i in range(10):
            w = int.from_bytes(raw[4 * i : 4 * i + 4], "little")
            row.append(w % (LOOSE_BOUNDS[i] + 1))
        cases.append(row)
    assert len(cases) == 45
    max_loose_val = limbs_to_fe(LOOSE_BOUNDS)
    out = []
    for idx, limbs in enumerate(cases, 1):
        val = limbs_to_fe(limbs)
        sq = (val * val) % P
        mul_max = (val * max_loose_val) % P
        limb_str = " ".join(str(x) for x in limbs)
        out.append(
            f"L vx:bnd:{idx} {limb_str} {fe_to_hex(val)} {fe_to_hex(sq)} {fe_to_hex(mul_max)}"
        )
    return out


def build_equal_bits():
    bases = [
        int_to_le32(0),
        shake("equal_bits base", 32),
    ]
    out = []
    for idx, b in enumerate(bases, 1):
        out.append(f"Q vx:eq:{idx} {b.hex()}")
    return out


def main():
    if len(sys.argv) != 1:
        sys.exit(__doc__)

    assert (SQRT_M1 * SQRT_M1) % P == P - 1
    assert (SQRT_M1 & 1) == 0

    lines = [
        "# Test vectors for packages/vx_crypto/field25519.vx.",
        "# Generated by packages/vx_crypto/tests/vectors/field25519.py.",
        "#",
        "# Sources:",
        "# - Exact-integer Python arithmetic in field25519.py for GF(2^255 - 19).",
        "# - draft-irtf-cfrg-ristretto255-decaf448-00, Appendix A.4 (SQRT_RATIO_M1).",
        "# - SHAKE-256 of labeled strings for pseudo-random inputs.",
    ]

    lines.append(
        f"C vx:const:1 {fe_to_hex(0)} {fe_to_hex(1)} {fe_to_hex(P - 1)} {fe_to_hex(SQRT_M1)}"
    )
    lines.extend(build_select_swap())
    lines.extend(build_encoding())
    lines.extend(build_unary())
    lines.extend(build_binary())
    lines.extend(build_distributivity())
    lines.extend(build_square_n())
    lines.extend(build_ristretto_sqrt_ratio())
    lines.extend(build_sqrt_ratio())
    lines.extend(build_bounds())
    lines.extend(build_equal_bits())

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
