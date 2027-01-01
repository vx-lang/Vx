#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes packages/vx_crypto/tests/vectors/edwards25519.txt for
tests/frontend/pass/packages/vx_crypto_edwards25519.vx.

Usage: python3 -I edwards25519.py > edwards25519.txt

Sources:
- RFC 8032, sections 5.1 and 5.1.1 to 5.1.4 (curve parameters, encoding,
  decoding and extended point formulas).
- Exact integer Python arithmetic in this script.
- SHAKE-256 with the prefix "vx_crypto edwards25519 " for deterministic inputs.

This script models the decoding rules of packages/vx_crypto/edwards25519.vx.
Decoding accepts y values from p to 2^255 - 1 modulo p and accepts x = 0 with
the sign bit set. Encoding always writes the canonical form.

Record format (one record per line, lowercase hex bytes):
  C <id> <name> <hex>
    Curve constants: b_enc, id_enc, d, bx, by.
  F <id> <bytes_hex>
    Input bytes with no x on the curve (must fail with NotOnCurve).
  N <id> <non_canon_hex> <canon_hex>
    Non-canonical encoding that decodes and re-encodes to canon_hex.
  T <id> <order> <enc_hex> <canon_hex>
    Small-order point (order divides 8), canonical or non-canonical encoding.
  A <id> <p_hex> <q_hex> <add_hex> <sub_hex> <neg_p_hex>
    Point addition, subtraction and negation.
  M <id> <scalar_hex> <p_hex> <out_hex>
    Scalar multiplication [scalar]P with canonical scalar < L.
  B <id> <scalar_hex> <out_hex>
    Base-point scalar multiplication [scalar]B with canonical scalar < L.
  D <id> <a_hex> <p_hex> <b_hex> <out_hex>
    Double scalar base multiplication [a]P + [b]B with a, b < 2^255.
  R <id> <a_hex> <b_hex> <p_hex> <q_hex>
    Distributivity inputs for [a](P + Q) = [a]P + [a]Q and [a + b]P = [a]P + [b]P.
"""
import hashlib
import sys


# Curve parameters from RFC 8032 section 5.1.
P = (1 << 255) - 19
L = (1 << 252) + 27742317777372353535851937790883648493
D = (-121665 * pow(121666, P - 2, P)) % P
TWO_D = (2 * D) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)

BX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
BY = 46316835694926478169428394003475163141307993866256225615783033603165251855960

ID_AFF = (0, 1)
B_AFF = (BX, BY)


def shake(label, n):
    """Returns n bytes from SHAKE-256 of the prefixed label."""
    return hashlib.shake_256(("vx_crypto edwards25519 " + label).encode()).digest(n)


def on_curve(aff):
    """Checks -x^2 + y^2 = 1 + d * x^2 * y^2 (mod p)."""
    x, y = aff
    x2 = (x * x) % P
    y2 = (y * y) % P
    return (y2 - x2) % P == (1 + D * x2 * y2) % P


def aff_to_ext(aff):
    """Converts an affine point (x, y) to extended coordinates (X, Y, Z, T)."""
    x, y = aff
    return (x % P, y % P, 1, (x * y) % P)


def ext_to_aff(pt):
    """Converts extended coordinates (X, Y, Z, T) to affine (x, y)."""
    x, y, z, _t = pt
    z_inv = pow(z, P - 2, P)
    return ((x * z_inv) % P, (y * z_inv) % P)


def ext_add(p1, p2):
    """Adds two extended points using RFC 8032 section 5.1.4 formulas."""
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % P
    b = ((y1 + x1) * (y2 + x2)) % P
    c = (t1 * TWO_D * t2) % P
    d = (z1 * 2 * z2) % P
    e = (b - a) % P
    f = (d - c) % P
    g = (d + c) % P
    h = (b + a) % P
    return ((e * f) % P, (g * h) % P, (f * g) % P, (e * h) % P)


def ext_double(p1):
    """Doubles an extended point using RFC 8032 section 5.1.4 formulas."""
    x1, y1, z1, _t1 = p1
    a = (x1 * x1) % P
    b = (y1 * y1) % P
    c = (2 * z1 * z1) % P
    h = (a + b) % P
    xy = (x1 + y1) % P
    e = (h - xy * xy) % P
    g = (a - b) % P
    f = (c + g) % P
    return ((e * f) % P, (g * h) % P, (f * g) % P, (e * h) % P)


def aff_add(p1, p2):
    """Adds two affine points via extended formulas and checks the curve equation."""
    res = ext_to_aff(ext_add(aff_to_ext(p1), aff_to_ext(p2)))
    assert on_curve(res)
    return res


def aff_neg(pt):
    """Returns the additive inverse (-x mod p, y)."""
    x, y = pt
    return ((-x) % P, y)


def aff_sub(p1, p2):
    """Computes p1 - p2 on edwards25519."""
    return aff_add(p1, aff_neg(p2))


def aff_mul(k, pt):
    """Computes [k]pt for any non-negative integer k."""
    assert k >= 0
    acc = (0, 1, 1, 0)
    cur = aff_to_ext(pt)
    n = k
    while n > 0:
        if n & 1:
            acc = ext_add(acc, cur)
        cur = ext_double(cur)
        n >>= 1
    res = ext_to_aff(acc)
    assert on_curve(res)
    return res


def aff_add_direct(p1, p2):
    """Computes affine addition directly from RFC 8032 section 3 to cross-check."""
    x1, y1 = p1
    x2, y2 = p2
    dxy = (D * x1 * x2 * y1 * y2) % P
    x3 = ((x1 * y2 + y1 * x2) * pow((1 + dxy) % P, P - 2, P)) % P
    y3 = ((y1 * y2 + x1 * x2) * pow((1 - dxy) % P, P - 2, P)) % P
    return (x3, y3)


def pt_encode(pt):
    """Encodes an affine point into its canonical 32-byte form (RFC 8032 section 5.1.2)."""
    x, y = pt
    assert 0 <= x < P and 0 <= y < P
    raw = bytearray(y.to_bytes(32, "little"))
    raw[31] |= (x & 1) << 7
    return bytes(raw)


def sqrt_y_to_x(y):
    """Recovers the non-negative x for y mod p, or returns None when no x exists."""
    y_mod = y % P
    u = (y_mod * y_mod - 1) % P
    v = (D * y_mod * y_mod + 1) % P
    v3 = pow(v, 3, P)
    v7 = pow(v, 7, P)
    cand = (u * v3 * pow((u * v7) % P, (P - 5) // 8, P)) % P
    check = (v * cand * cand) % P
    if check == u:
        x = cand
    elif check == (-u) % P:
        x = (cand * SQRT_M1) % P
    else:
        return None
    if (x & 1) == 1:
        x = (-x) % P
    return x


def pt_decode_model(raw):
    """Decodes 32 bytes using the Vx model: y in [p, 2^255 - 1] reduces mod p,
    and x = 0 with bit 255 set decodes to (0, y)."""
    if len(raw) != 32:
        return None
    val = int.from_bytes(raw, "little")
    sign = (val >> 255) & 1
    y = (val & ((1 << 255) - 1)) % P
    x = sqrt_y_to_x(y)
    if x is None:
        return None
    if sign == 1 and x != 0:
        x = (-x) % P
    pt = (x, y)
    assert on_curve(pt)
    return pt


def encode_raw(y_raw, sign):
    """Packs a 255-bit integer y_raw and a 1-bit sign into 32 little-endian bytes."""
    assert 0 <= y_raw < (1 << 255)
    assert sign in (0, 1)
    return (y_raw | (sign << 255)).to_bytes(32, "little")


def scalar_bytes(k):
    """Encodes a 255-bit integer as 32 little-endian bytes."""
    assert 0 <= k < (1 << 255)
    return k.to_bytes(32, "little")


def shake_scalar(label):
    """Derives a canonical scalar in [0, L) from SHAKE-256."""
    return int.from_bytes(shake(label, 64), "little") % L


def shake_scalar_255(label):
    """Derives a 255-bit integer in [0, 2^255) from SHAKE-256."""
    val = int.from_bytes(shake(label, 32), "little")
    return val & ((1 << 255) - 1)


def shake_point(label):
    """Derives a valid curve point by hashing successive counters until decoding succeeds."""
    ctr = 0
    while True:
        cand = shake(f"{label} {ctr}", 32)
        val = int.from_bytes(cand, "little")
        y = val & ((1 << 255) - 1)
        if y < P:
            pt = pt_decode_model(cand)
            if pt is not None:
                return pt
        ctr += 1


def shake_non_curve(label):
    """Derives 32 bytes with canonical y < p that have no x on the curve."""
    ctr = 0
    while True:
        cand = shake(f"{label} {ctr}", 32)
        val = int.from_bytes(cand, "little")
        y = val & ((1 << 255) - 1)
        if y < P and pt_decode_model(cand) is None:
            return cand, y
        ctr += 1


def find_small_order_points():
    """Finds all 8 points T with [8]T = identity by projecting small curve points via [L]P."""
    found = {}
    for y in range(256):
        x = sqrt_y_to_x(y)
        if x is None:
            continue
        for sx in (x, (-x) % P):
            t = aff_mul(L, (sx, y))
            assert aff_mul(8, t) == ID_AFF
            enc = pt_encode(t)
            if enc not in found:
                # Find the exact order dividing 8.
                cur = ID_AFF
                order = 0
                for step in range(1, 9):
                    cur = aff_add(cur, t)
                    if cur == ID_AFF:
                        order = step
                        break
                assert order in (1, 2, 4, 8)
                found[enc] = (order, t)
        if len(found) == 8:
            break
    assert len(found) == 8, f"expected 8 small-order points, found {len(found)}"
    # Sort deterministically by (order, canonical encoding).
    ordered = sorted(found.items(), key=lambda kv: (kv[1][0], kv[0]))
    return [(order, pt, enc) for enc, (order, pt) in ordered]


def verify_self_checks():
    """Checks basic mathematical identities from RFC 8032 section 5.1."""
    d_rfc = 37095705934669439343138083508754565189542113879843219016388785533085940283555
    assert D == d_rfc
    assert BY == (4 * pow(5, P - 2, P)) % P
    assert (BX & 1) == 0
    assert on_curve(ID_AFF)
    assert on_curve(B_AFF)
    assert aff_mul(L, B_AFF) == ID_AFF
    assert aff_add(B_AFF, B_AFF) == aff_add_direct(B_AFF, B_AFF)
    b3 = aff_add(aff_add(B_AFF, B_AFF), B_AFF)
    assert b3 == aff_add_direct(aff_add_direct(B_AFF, B_AFF), B_AFF)
    assert pt_decode_model(pt_encode(B_AFF)) == B_AFF
    assert pt_decode_model(pt_encode(ID_AFF)) == ID_AFF


def main():
    if len(sys.argv) != 1:
        sys.exit(__doc__)

    verify_self_checks()
    torsion = find_small_order_points()
    torsion_pts = [pt for _o, pt, _e in torsion]

    lines = [
        "# Test vectors for packages/vx_crypto/edwards25519.vx.",
        "# Generated by packages/vx_crypto/tests/vectors/edwards25519.py.",
        "#",
        "# Sources:",
        "# - RFC 8032, sections 5.1 and 5.1.1 to 5.1.4.",
        "# - Exact integer Python arithmetic in edwards25519.py.",
        "# - SHAKE-256 with prefix \"vx_crypto edwards25519 \" for inputs.",
    ]

    # 1. Curve constants: B, identity, d, x(B), y(B).
    lines.append(f"C const:b_enc b_enc {pt_encode(B_AFF).hex()}")
    lines.append(f"C const:id_enc id_enc {pt_encode(ID_AFF).hex()}")
    lines.append(f"C const:d d {D.to_bytes(32, 'little').hex()}")
    lines.append(f"C const:bx bx {BX.to_bytes(32, 'little').hex()}")
    lines.append(f"C const:by by {BY.to_bytes(32, 'little').hex()}")

    # 2. Decoding failures: y values with no x on the curve.
    # Include all y in [p, 2^255 - 1] with no x (both sign bits), small canonical y,
    # and 20 SHAKE-256 canonical y values.
    seen_bad_y = set()
    fail_idx = 0
    for k in range(19):
        if sqrt_y_to_x(k) is None:
            for sign in (0, 1):
                raw = encode_raw(P + k, sign)
                assert pt_decode_model(raw) is None
                fail_idx += 1
                lines.append(f"F fail:ge_p_{k}_s{sign} {raw.hex()}")
            seen_bad_y.add(k)

    small_bad_count = 0
    y_scan = 2
    while small_bad_count < 10:
        if y_scan not in seen_bad_y and sqrt_y_to_x(y_scan) is None:
            sign = small_bad_count & 1
            raw = encode_raw(y_scan, sign)
            assert pt_decode_model(raw) is None
            fail_idx += 1
            small_bad_count += 1
            seen_bad_y.add(y_scan)
            lines.append(f"F fail:small_{y_scan}_s{sign} {raw.hex()}")
        y_scan += 1

    rand_bad_count = 0
    rand_try = 0
    while rand_bad_count < 20:
        raw, y_val = shake_non_curve(f"decode_fail {rand_try}")
        rand_try += 1
        if y_val not in seen_bad_y:
            seen_bad_y.add(y_val)
            rand_bad_count += 1
            fail_idx += 1
            lines.append(f"F fail:rand_{rand_bad_count} {raw.hex()}")
    assert len(seen_bad_y) >= 35

    # 3. Non-canonical encodings: every y in [p, 2^255 - 1] on the curve (both sign bits),
    # plus canonical y values with x = 0 and sign bit set.
    non_canon_records = []
    for k in range(19):
        if sqrt_y_to_x(k) is not None:
            for sign in (0, 1):
                raw = encode_raw(P + k, sign)
                pt = pt_decode_model(raw)
                assert pt is not None
                canon = pt_encode(pt)
                assert raw != canon
                non_canon_records.append((f"nc:ge_p_{k}_s{sign}", raw, canon))
    for name, y_val in (("y1", 1), ("ym1", P - 1)):
        raw = encode_raw(y_val, 1)
        pt = pt_decode_model(raw)
        assert pt == (0, y_val)
        canon = pt_encode(pt)
        assert raw != canon
        non_canon_records.append((f"nc:x0_{name}_s1", raw, canon))
    for vid, raw, canon in non_canon_records:
        lines.append(f"N {vid} {raw.hex()} {canon.hex()}")

    # 4. All 8 small-order points, canonical and non-canonical encodings.
    for idx, (order, pt, canon) in enumerate(torsion):
        lines.append(f"T small:ord{order}_{idx} {order} {canon.hex()} {canon.hex()}")
        x, y = pt
        # Check non-canonical encodings for this small-order point.
        if x == 0:
            nc_sign = encode_raw(y, 1)
            assert pt_decode_model(nc_sign) == pt
            lines.append(f"T small:ord{order}_{idx}_x0s1 {order} {nc_sign.hex()} {canon.hex()}")
        if y < 19:
            signs = (0, 1) if x == 0 else (x & 1,)
            for sign in signs:
                nc_y = encode_raw(P + y, sign)
                assert pt_decode_model(nc_y) == pt
                lines.append(f"T small:ord{order}_{idx}_gep_s{sign} {order} {nc_y.hex()} {canon.hex()}")

    # Prepare deterministic random points and mixed-order points for later groups.
    rand_pts = [shake_point(f"pt {i}") for i in range(40)]
    prime_pts = [aff_mul(shake_scalar(f"prime_pt {i}"), B_AFF) for i in range(24)]
    mixed_pts = [
        aff_add(prime_pts[i % len(prime_pts)], torsion_pts[1 + (i % 7)])
        for i in range(14)
    ]

    # 5. Addition, subtraction and negation (48 cases).
    add_cases = [
        ("add:id_id", ID_AFF, ID_AFF),
        ("add:id_b", ID_AFF, B_AFF),
        ("add:b_id", B_AFF, ID_AFF),
        ("add:b_b", B_AFF, B_AFF),
        ("add:b_negb", B_AFF, aff_neg(B_AFF)),
        ("add:negb_b", aff_neg(B_AFF), B_AFF),
    ]
    # Small-order pairs and small-order with B (16 cases).
    for i in range(8):
        add_cases.append((f"add:t{i}_t{(i * 3 + 1) % 8}", torsion_pts[i], torsion_pts[(i * 3 + 1) % 8]))
    for i in range(8):
        add_cases.append((f"add:b_t{i}", B_AFF, torsion_pts[i]))
    # Mixed-order pairs (10 cases).
    for i in range(8):
        add_cases.append((f"add:mix_{i}", mixed_pts[i], mixed_pts[(i + 3) % len(mixed_pts)]))
    add_cases.append(("add:mix_self", mixed_pts[0], mixed_pts[0]))
    add_cases.append(("add:mix_neg", mixed_pts[1], aff_neg(mixed_pts[1])))
    # Random curve points (16 cases).
    for i in range(14):
        add_cases.append((f"add:rand_{i}", rand_pts[2 * i], rand_pts[2 * i + 1]))
    add_cases.append(("add:rand_self", rand_pts[28], rand_pts[28]))
    add_cases.append(("add:rand_neg", rand_pts[29], aff_neg(rand_pts[29])))
    assert len(add_cases) == 48
    for vid, p, q in add_cases:
        s_add = aff_add(p, q)
        s_sub = aff_sub(p, q)
        s_neg = aff_neg(p)
        assert s_add == aff_add_direct(p, q)
        lines.append(
            f"A {vid} {pt_encode(p).hex()} {pt_encode(q).hex()} "
            f"{pt_encode(s_add).hex()} {pt_encode(s_sub).hex()} {pt_encode(s_neg).hex()}"
        )

    # 6. point_scalar_mult (104 cases).
    all_eights = int.from_bytes(bytes([0x88] * 31 + [0x08]), "little")
    all_sevens = int.from_bytes(bytes([0x77] * 31 + [0x07]), "little")
    alt_87 = int.from_bytes(bytes([0x87] * 31 + [0x07]), "little")
    assert all_eights < L and all_sevens < L and alt_87 < L

    sm_cases = []
    # 24 cases on B.
    b_scalars = [
        ("0", 0), ("1", 1), ("2", 2), ("3", 3), ("7", 7), ("8", 8),
        ("9", 9), ("15", 15), ("16", 16), ("255", 255),
        ("l_m1", L - 1), ("l_m2", L - 2), ("l_m8", L - 8),
        ("all8", all_eights), ("all7", all_sevens), ("alt87", alt_87),
        ("pow64", 1 << 64), ("pow128", 1 << 128), ("pow192", 1 << 192), ("pow251", 1 << 251),
    ]
    for name, s in b_scalars:
        sm_cases.append((f"sm:b_{name}", s, B_AFF))
    for i in range(4):
        sm_cases.append((f"sm:b_r{i}", shake_scalar(f"sm_b {i}"), B_AFF))
    # 4 cases on identity.
    for name, s in (("0", 0), ("1", 1), ("l_m1", L - 1), ("r", shake_scalar("sm_id 0"))):
        sm_cases.append((f"sm:id_{name}", s, ID_AFF))
    # 24 cases on small-order points (3 scalars per torsion point).
    torsion_scalars = [0, 1, 2, 7, 8, L - 1]
    for i in range(8):
        for j in range(3):
            if j < 2:
                s = torsion_scalars[(i + 2 * j) % len(torsion_scalars)]
            else:
                s = shake_scalar(f"sm_t {i} {j}")
            sm_cases.append((f"sm:t{i}_{j}", s, torsion_pts[i]))
    # 24 cases on mixed-order points.
    mix_edge = [0, 1, 2, 8, L - 1, all_eights]
    for i in range(24):
        pt = mixed_pts[i % len(mixed_pts)]
        s = mix_edge[i] if i < len(mix_edge) else shake_scalar(f"sm_mix {i}")
        sm_cases.append((f"sm:mix_{i}", s, pt))
    # 28 cases on random curve points.
    rand_edge = [0, 1, 2, 7, 8, L - 1, all_eights, all_sevens]
    for i in range(28):
        pt = rand_pts[i % len(rand_pts)]
        s = rand_edge[i] if i < len(rand_edge) else shake_scalar(f"sm_rand {i}")
        sm_cases.append((f"sm:rand_{i}", s, pt))
    assert len(sm_cases) == 104
    for vid, s, pt in sm_cases:
        out = aff_mul(s, pt)
        lines.append(f"M {vid} {scalar_bytes(s).hex()} {pt_encode(pt).hex()} {pt_encode(out).hex()}")

    # 7. point_scalar_base_mult (52 cases).
    base_cases = [
        ("bm:0", 0), ("bm:1", 1), ("bm:2", 2), ("bm:3", 3), ("bm:4", 4),
        ("bm:7", 7), ("bm:8", 8), ("bm:9", 9), ("bm:15", 15), ("bm:16", 16),
        ("bm:17", 17), ("bm:l_m1", L - 1), ("bm:l_m2", L - 2), ("bm:l_m8", L - 8),
        # Isolate every stride 0..3 with positive and negative radix-16 digits.
        ("bm:s0_p1", 1), ("bm:s0_n8", 8), ("bm:s0_n1", 15),
        ("bm:s1_p1", 1 << 64), ("bm:s1_n8", 8 << 64), ("bm:s1_n1", 15 << 64),
        ("bm:s2_p1", 1 << 128), ("bm:s2_n8", 8 << 128), ("bm:s2_n1", 15 << 128),
        ("bm:s3_p1", 1 << 192), ("bm:s3_n8", 8 << 192), ("bm:s3_p251", 1 << 251),
        ("bm:all8", all_eights), ("bm:all7", all_sevens),
    ]
    for i in range(24):
        base_cases.append((f"bm:r{i}", shake_scalar(f"bm_rand {i}")))
    assert len(base_cases) == 52
    for vid, s in base_cases:
        assert 0 <= s < L
        out = aff_mul(s, B_AFF)
        lines.append(f"B {vid} {scalar_bytes(s).hex()} {pt_encode(out).hex()}")

    # 8. point_var_time_double_scalar_base_mult (112 cases).
    max_255 = (1 << 255) - 1
    dsm_cases = [
        # Both zero (3 cases).
        ("dsm:0_0_b", 0, B_AFF, 0),
        ("dsm:0_0_r", 0, rand_pts[0], 0),
        ("dsm:0_0_t", 0, torsion_pts[4], 0),
    ]
    # a = 0, b != 0 (20 cases).
    b_only_vals = [
        1, 2, 3, 5, 7, 15, 31, 63, 64, 65, 127, L - 1, L, 1 << 254, max_255,
    ]
    for i, bv in enumerate(b_only_vals):
        dsm_cases.append((f"dsm:a0_e{i}", 0, rand_pts[i % 8], bv))
    for i in range(5):
        dsm_cases.append((f"dsm:a0_r{i}", 0, mixed_pts[i], shake_scalar_255(f"dsm_a0 {i}")))
    # a != 0, b = 0 (20 cases).
    a_only_vals = [
        1, 2, 3, 5, 7, 9, 15, 16, 17, 31, L - 1, L, 1 << 254, max_255,
    ]
    for i, av in enumerate(a_only_vals):
        pt = B_AFF if i % 4 == 0 else (torsion_pts[i % 8] if i % 4 == 1 else (mixed_pts[i % 7] if i % 4 == 2 else rand_pts[i]))
        dsm_cases.append((f"dsm:b0_e{i}", av, pt, 0))
    for i in range(6):
        pt = rand_pts[10 + i] if i < 4 else mixed_pts[i]
        dsm_cases.append((f"dsm:b0_r{i}", shake_scalar_255(f"dsm_b0 {i}"), pt, 0))
    # Small and aligned NAF step coverage (20 cases).
    small_pairs = [
        (1, 1, B_AFF),
        (1, 3, rand_pts[1]),
        (3, 1, rand_pts[2]),
        (15, 63, rand_pts[3]),
        (2, 2, rand_pts[4]),
        (2, 1, rand_pts[5]),
        (1, 2, rand_pts[6]),
        (3, 5, rand_pts[7]),
        (17, 65, rand_pts[8]),
        (1 << 1, 1 << 1, rand_pts[9]),
        (1 << 5, 1 << 5, rand_pts[10]),
        (1 << 100, 1 << 100, rand_pts[11]),
        (1 << 250, 1 << 250, rand_pts[12]),
        (127, 127, mixed_pts[2]),
        (63, 15, torsion_pts[5]),
        (12345, L - 12345, B_AFF),
        (L - 1, 1, B_AFF),
        (255, 255, rand_pts[13]),
        (510, 510, rand_pts[14]),
        (31, 63, ID_AFF),
    ]
    for i, (av, bv, pt) in enumerate(small_pairs):
        dsm_cases.append((f"dsm:naf_{i}", av, pt, bv))
    # Large values (14 cases).
    large_pairs = [
        (L - 1, L - 1, B_AFF),
        (L - 1, L - 1, rand_pts[15]),
        (L - 1, 1, rand_pts[16]),
        (1, L - 1, rand_pts[17]),
        (L, L, rand_pts[18]),
        (L, L, torsion_pts[6]),
        (L + 1, L - 1, mixed_pts[3]),
        (max_255, max_255, B_AFF),
        (max_255, max_255, rand_pts[19]),
        (max_255, 1, mixed_pts[4]),
        (1, max_255, torsion_pts[7]),
        (1 << 254, 1 << 254, rand_pts[20]),
        (max_255 - 1, max_255 - 2, rand_pts[21]),
        (L - 2, L + 2, mixed_pts[5]),
    ]
    for i, (av, bv, pt) in enumerate(large_pairs):
        dsm_cases.append((f"dsm:large_{i}", av, pt, bv))
    # Random SHAKE-256 pairs (35 cases).
    for i in range(35):
        if i % 2 == 0:
            av = shake_scalar(f"dsm_ra {i}")
            bv = shake_scalar(f"dsm_rb {i}")
        else:
            av = shake_scalar_255(f"dsm_ra255 {i}")
            bv = shake_scalar_255(f"dsm_rb255 {i}")
        if i % 5 == 0:
            pt = B_AFF
        elif i % 5 == 1:
            pt = torsion_pts[i % 8]
        elif i % 5 == 2:
            pt = mixed_pts[i % len(mixed_pts)]
        else:
            pt = rand_pts[i % len(rand_pts)]
        dsm_cases.append((f"dsm:rand_{i}", av, pt, bv))
    assert len(dsm_cases) == 112
    for vid, av, pt, bv in dsm_cases:
        out = aff_add(aff_mul(av, pt), aff_mul(bv, B_AFF))
        lines.append(
            f"D {vid} {scalar_bytes(av).hex()} {pt_encode(pt).hex()} "
            f"{scalar_bytes(bv).hex()} {pt_encode(out).hex()}"
        )

    # 9. Distributivity inputs (36 cases).
    # Each case satisfies both [a](P + Q) = [a]P + [a]Q and [(a + b) mod L]P = [a]P + [b]P.
    # Prime-order P covers both a + b < L and a + b >= L.
    # Torsion and mixed-order P keep a + b < L so scalar addition does not wrap modulo L.
    for i in range(36):
        if i < 20:
            p = prime_pts[i % len(prime_pts)]
            q = rand_pts[i % len(rand_pts)] if i % 2 == 0 else torsion_pts[i % 8]
            a = shake_scalar(f"dist_pa {i}")
            b = shake_scalar(f"dist_pb {i}")
            if i >= 10:
                # Force a + b >= L to check modular reduction on prime-order P.
                a = (L - 1) - (a % (L // 3))
                b = (L - 1) - (b % (L // 3))
                assert a + b >= L
            else:
                a = a % (L // 2)
                b = b % (L // 2)
                assert a + b < L
        else:
            idx = i - 20
            p = torsion_pts[idx % 8] if idx < 8 else mixed_pts[(idx - 8) % len(mixed_pts)]
            q = rand_pts[(20 + idx) % len(rand_pts)] if idx % 2 == 0 else mixed_pts[idx % len(mixed_pts)]
            a = shake_scalar(f"dist_ga {idx}") % (L // 2)
            b = shake_scalar(f"dist_gb {idx}") % (L // 2)
            assert a + b < L
        # Cross-check both laws in Python.
        assert aff_mul(a, aff_add(p, q)) == aff_add(aff_mul(a, p), aff_mul(a, q))
        assert aff_mul((a + b) % L, p) == aff_add(aff_mul(a, p), aff_mul(b, p))
        lines.append(
            f"R dist:{i} {scalar_bytes(a).hex()} {scalar_bytes(b).hex()} "
            f"{pt_encode(p).hex()} {pt_encode(q).hex()}"
        )

    print("\n".join(lines))


if __name__ == "__main__":
    main()
