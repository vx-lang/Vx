#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Computes edwards25519 curve constants and basepoint tables from RFC 8032.

Usage: python3 -I edwards25519_tables.py

Sources:
- RFC 8032, section 5.1 (prime p, curve constant d, base point B, group order L).
- Field limb layout of packages/vx_crypto/field25519.vx (10 alternating 26/25-bit limbs).

Run this script to verify all constants and print the Vx constant tables used by
packages/vx_crypto/edwards25519.vx.
"""

# RFC 8032, section 5.1 parameters.
P = (1 << 255) - 19
L = (1 << 252) + 27742317777372353535851937790883648493

D = (-121665 * pow(121666, P - 2, P)) % P
D_RFC = 37095705934669439343138083508754565189542113879843219016388785533085940283555
assert D == D_RFC, "d does not match RFC 8032 section 5.1"

TWO_D = (2 * D) % P

BX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
BY = 46316835694926478169428394003475163141307993866256225615783033603165251855960
assert BY == (4 * pow(5, P - 2, P)) % P, "y(B) does not equal 4 / 5 mod p"

IDENTITY = (0, 1)
BASE_B = (BX, BY)

# Field25519 10-limb layout: alternating 26-bit and 25-bit unsigned limbs.
SHIFTS = (0, 26, 51, 77, 102, 128, 153, 179, 204, 230)
WIDTHS = (26, 25, 26, 25, 26, 25, 26, 25, 26, 25)


def on_curve(pt):
    """Checks -x^2 + y^2 == 1 + d * x^2 * y^2 (mod p)."""
    x, y = pt
    x2 = (x * x) % P
    y2 = (y * y) % P
    lhs = (y2 - x2) % P
    rhs = (1 + D * x2 * y2) % P
    return lhs == rhs


def affine_add(p1, p2):
    """Adds two affine points on -x^2 + y^2 = 1 + d * x^2 * y^2 (mod p)."""
    x1, y1 = p1
    x2, y2 = p2
    dxy = (D * x1 * x2 * y1 * y2) % P
    x3 = ((x1 * y2 + y1 * x2) * pow((1 + dxy) % P, P - 2, P)) % P
    y3 = ((y1 * y2 + x1 * x2) * pow((1 - dxy) % P, P - 2, P)) % P
    res = (x3, y3)
    assert on_curve(res)
    return res


def affine_mul(k, pt):
    """Computes [k]pt by double-and-add in exact affine arithmetic."""
    assert k >= 0
    acc = IDENTITY
    cur = pt
    n = k
    while n > 0:
        if n & 1:
            acc = affine_add(acc, cur)
        cur = affine_add(cur, cur)
        n >>= 1
    return acc


def to_limbs(val):
    """Splits a field element mod p into 10 alternating 26/25-bit limbs."""
    v = val % P
    limbs = [(v >> s) & ((1 << w) - 1) for s, w in zip(SHIFTS, WIDTHS)]
    assert sum(l << s for l, s in zip(limbs, SHIFTS)) == v
    for i, (l, w) in enumerate(zip(limbs, WIDTHS)):
        assert 0 <= l < (1 << w), f"limb {i} out of range"
    return limbs


def affine_summand_limbs(pt):
    """Returns 30 limbs: (y - x), (y + x), (2 * d * x * y) mod p."""
    x, y = pt
    ymx = (y - x) % P
    ypx = (y + x) % P
    tdxy = (TWO_D * x * y) % P
    return to_limbs(ymx) + to_limbs(ypx) + to_limbs(tdxy)


def format_fe_call(name, val):
    limbs = to_limbs(val)
    hex_limbs = ", ".join(f"0x{l:07x}u64" for l in limbs)
    return f"  // {name}\n  fe_from_tight_limbs({hex_limbs})"


def format_tensor(name, flat_limbs):
    lines = [f"const {name} : Tensor<u64, [{len(flat_limbs)}]> = ["]
    for i in range(0, len(flat_limbs), 10):
        chunk = ", ".join(f"0x{v:07x}u64" for v in flat_limbs[i : i + 10])
        comma = "," if i + 10 < len(flat_limbs) else ""
        lines.append(f"  {chunk}{comma}")
    lines.append("];")
    return "\n".join(lines)


def main():
    assert on_curve(IDENTITY)
    assert on_curve(BASE_B)
    assert affine_mul(L, BASE_B) == IDENTITY, "[L]B must be identity"

    # Sanity-check limb packing against sqrt(-1) in field25519.vx.
    sqrt_m1 = pow(2, (P - 1) // 4, P)
    assert to_limbs(sqrt_m1) == [
        0x20EA0B0, 0x186C9D2, 0x08F189D, 0x035697F, 0x0BD0C60,
        0x1FBD7A7, 0x2804C9E, 0x1E16569, 0x004FC1D, 0x0AE0C92,
    ], "limb layout mismatch with field25519.vx"

    print("// === Curve and generator constants ===")
    print(format_fe_call("d = -121665 / 121666 mod p", D))
    print(format_fe_call("2*d mod p", TWO_D))
    print(format_fe_call("X(B)", BX))
    print(format_fe_call("Y(B)", BY))
    print(format_fe_call("T(B) = X(B)*Y(B) mod p", (BX * BY) % P))
    print()

    # Table 1: 4-strided signed radix-16 basepoint table.
    # For stride s in 0..4, base_s = [2^(64*s)]B, multiples m = 1..8.
    stride_limbs = []
    for s in range(4):
        stride_base = affine_mul(1 << (64 * s), BASE_B)
        cur = IDENTITY
        for m in range(1, 9):
            cur = affine_add(cur, stride_base)
            assert cur == affine_mul(m * (1 << (64 * s)), BASE_B)
            stride_limbs.extend(affine_summand_limbs(cur))
    assert len(stride_limbs) == 4 * 8 * 30
    print("// === 4-strided radix-16 basepoint table (4 * 8 = 32 affine points) ===")
    print(format_tensor("BASE_STRIDE4_TABLE", stride_limbs))
    print()

    # Table 2: Width-7 NAF odd multiples of B: [1]B, [3]B, ..., [63]B (32 affine points).
    naf7_limbs = []
    two_b = affine_add(BASE_B, BASE_B)
    cur = BASE_B
    for idx in range(32):
        odd = 2 * idx + 1
        assert cur == affine_mul(odd, BASE_B)
        naf7_limbs.extend(affine_summand_limbs(cur))
        cur = affine_add(cur, two_b)
    assert len(naf7_limbs) == 32 * 30
    print("// === Width-7 NAF odd multiples of B (32 affine points: 1B, 3B, ..., 63B) ===")
    print(format_tensor("BASE_NAF7_ODD_TABLE", naf7_limbs))


if __name__ == "__main__":
    main()
