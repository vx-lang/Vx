#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes packages/vx_crypto/tests/vectors/scalar25519.txt for
tests/frontend/pass/packages/vx_crypto_scalar25519.vx.

Usage: python3 -I scalar25519.py > scalar25519.txt

Sources:
- Exact-integer Python arithmetic in this script modulo
  L = 2^252 + 27742317777372353535851937790883648493.
- SHAKE-256 of labeled strings for pseudo-random inputs.

Record format (one record per line, lowercase hex bytes, decimal integers):
  C <id> <in32> <is_canonical>
  U <id> <in64> <out32>
  K <id> <in32> <out32>
  A <id> <a> <b> <c> <add> <sub> <neg> <mul> <mul_add>
  R <id> <a> <d0> ... <d63>
  N <id> <a> <w> <d0> ... <d255>
  Q <id> <base32>
"""
import hashlib
import sys

L = (1 << 252) + 27742317777372353535851937790883648493
MAX_256 = (1 << 256) - 1
MAX_512 = (1 << 512) - 1
BARRETT_MU = (1 << 560) // L


def shake(label, n):
    return hashlib.shake_256(("vx_crypto scalar25519 " + label).encode()).digest(n)


def to_le32(x):
    assert 0 <= x <= MAX_256
    return x.to_bytes(32, "little")


def to_le64(x):
    assert 0 <= x <= MAX_512
    return x.to_bytes(64, "little")


def s_hex(x):
    return (x % L).to_bytes(32, "little").hex()


def barrett_rem(x):
    """Computes the pre-subtraction remainder of base-2^28 Barrett reduction."""
    q1 = x >> 252
    q3 = (q1 * BARRETT_MU) >> 308
    r1 = x & ((1 << 308) - 1)
    r2 = (q3 * L) & ((1 << 308) - 1)
    return (r1 - r2) & ((1 << 308) - 1)


def find_two_sub_input(rem_mod_l, step_back=0):
    """Finds x = q * L + rem_mod_l below 2^512 whose Barrett remainder is at least 2 * L."""
    # Set x mod 2^252 to 2^252 - 1 so the discarded low part approaches L.
    q0 = ((-1 - rem_mod_l) * pow(L, -1, 1 << 252)) % (1 << 252)
    q_max = (MAX_512 - rem_mod_l) // L
    m = (q_max - q0) // (1 << 252) - step_back
    assert m >= 0
    q = q0 + m * (1 << 252)
    x = q * L + rem_mod_l
    assert 0 <= x <= MAX_512
    assert x % L == rem_mod_l
    rem = barrett_rem(x)
    assert rem >= 2 * L and rem < 3 * L
    return x


def clamp_scalar(b):
    assert len(b) == 32
    buf = bytearray(b)
    buf[0] &= 248
    buf[31] = (buf[31] & 127) | 64
    return int.from_bytes(buf, "little") % L


def signed_radix16(x):
    """Encodes canonical scalar x as 64 signed radix-16 digits."""
    assert 0 <= x < L
    raw = to_le32(x)
    digits = []
    carry = 0
    for i, byte in enumerate(raw):
        lo = (byte & 15) + carry
        c0 = (lo + 8) >> 4
        digits.append(lo - (c0 << 4))
        carry = c0

        hi = (byte >> 4) + carry
        if i < 31:
            c1 = (hi + 8) >> 4
            digits.append(hi - (c1 << 4))
            carry = c1
        else:
            digits.append(hi)
    assert len(digits) == 64
    for i in range(63):
        assert -8 <= digits[i] < 8
    assert -8 <= digits[63] <= 8
    rebuilt = sum(d * (16 ** i) for i, d in enumerate(digits))
    assert rebuilt == x
    return digits


def width_w_naf(x, w):
    """Computes the 256-digit width-w non-adjacent form of x below 2^255."""
    assert 0 <= x < (1 << 255)
    assert 2 <= w <= 8
    width = 1 << w
    half = 1 << (w - 1)
    k = x
    digits = []
    for _ in range(256):
        if k & 1:
            rem = k & (width - 1)
            if rem >= half:
                d = rem - width
            else:
                d = rem
            k -= d
            digits.append(d)
        else:
            digits.append(0)
        k >>= 1
    assert k == 0
    # Check every NAF invariant and exact integer reconstruction.
    for i, d in enumerate(digits):
        if d != 0:
            assert (d & 1) == 1
            assert -half < d < half
            for j in range(i + 1, min(i + w, 256)):
                assert digits[j] == 0
    rebuilt = sum(d * (1 << i) for i, d in enumerate(digits))
    assert rebuilt == x
    return digits


def build_canonical():
    canon_edges = [
        0,
        1,
        2,
        3,
        L // 2,
        (1 << 252) - 1,
        1 << 252,
        (1 << 252) + 1,
        L - 1000,
        L - 2,
        L - 1,
        (1 << 28) - 1,
        1 << 28,
        (1 << 56) - 1,
        1 << 56,
        (1 << 84) - 1,
        (1 << 112) - 1,
        (1 << 140) - 1,
        (1 << 168) - 1,
        (1 << 196) - 1,
        (1 << 224) - 1,
        1 << 251,
    ]
    # Subtract one unit from each 28-bit limb position of L to check borrow chains.
    for i in range(10):
        canon_edges.append(L - (1 << (28 * i)))

    noncanon_edges = [
        L,
        L + 1,
        L + 2,
        2 * L - 1,
        2 * L,
        2 * L + 1,
        (1 << 253) - 1,
        1 << 253,
        1 << 254,
        (1 << 255) - 1,
        1 << 255,
        MAX_256 - 1,
        MAX_256,
    ]
    for i in range(9):
        noncanon_edges.append(L + (1 << (28 * i)))
    for i in range(9):
        noncanon_edges.append(L | (0x0FFFFFFF << (28 * i)))
    noncanon_edges.append(L | (0xF << 252))

    items = []
    for v in canon_edges:
        assert 0 <= v < L
        items.append((to_le32(v), 1))
    for i in range(23):
        v = int.from_bytes(shake(f"canon ok {i}", 32), "little") % L
        items.append((to_le32(v), 1))
    for v in noncanon_edges:
        assert L <= v <= MAX_256
        items.append((to_le32(v), 0))
    for i in range(11):
        v = L + (int.from_bytes(shake(f"canon near {i}", 32), "little") % L)
        items.append((to_le32(v), 0))
    for i in range(12):
        span = (1 << 256) - L
        v = L + (int.from_bytes(shake(f"canon wide {i}", 32), "little") % span)
        items.append((to_le32(v), 0))
    assert len(items) == 110
    out = []
    for idx, (raw, is_ok) in enumerate(items, 1):
        out.append(f"C vx:can:{idx} {raw.hex()} {is_ok}")
    return out


def build_uniform():
    edges = [
        0,
        1,
        2,
        L - 2,
        L - 1,
        L,
        L + 1,
        2 * L - 1,
        2 * L,
        2 * L + 1,
        3 * L - 1,
        3 * L,
        (1 << 252) - 1,
        1 << 252,
        MAX_256,
        1 << 256,
        (1 << 280) - 1,
        1 << 280,
        (1 << 308) - 1,
        1 << 308,
        MAX_512 - 1,
        MAX_512,
    ]
    # Multiples of L across the 512-bit range.
    for k in (4, 17, 1 << 28, 1 << 56, 1 << 128, 1 << 252, MAX_512 // L):
        edges.append(k * L)
    edges.append((MAX_512 // L) * L - 1)

    # Inputs below 2^512 where Barrett reduction requires both final subtractions.
    edges.append(find_two_sub_input(0, step_back=0))
    edges.append(find_two_sub_input(0, step_back=1))
    edges.append(find_two_sub_input(1, step_back=0))
    edges.append(find_two_sub_input(17, step_back=0))
    edges.append(find_two_sub_input((1 << 180) + 12345, step_back=0))

    # Single set bits spanning every byte and 28-bit limb boundary.
    bit_positions = [
        0, 1, 7, 8, 15, 27, 28, 29, 55, 56, 63, 64, 83, 84,
        111, 112, 127, 128, 139, 140, 167, 168, 195, 196, 223, 224,
        251, 252, 253, 255, 256, 279, 280, 307, 308, 336, 364, 392,
        420, 448, 476, 504, 510, 511,
    ]
    for bit in bit_positions:
        edges.append(1 << bit)

    raw_list = [to_le64(v) for v in edges]
    for i in range(51):
        raw_list.append(shake(f"uniform {i}", 64))
    assert len(raw_list) == 130
    out = []
    for idx, raw in enumerate(raw_list, 1):
        val = int.from_bytes(raw, "little") % L
        out.append(f"U vx:uni:{idx} {raw.hex()} {s_hex(val)}")
    return out


def build_clamping():
    raw_list = [
        bytes(32),
        b"\xff" * 32,
    ]
    # Single bit set on zero input for clamped bits and their neighbors.
    for bit in (0, 1, 2, 3, 4, 252, 253, 254, 255):
        raw_list.append(to_le32(1 << bit))
    # Single bit cleared on all-ones input for clamped bits and their neighbors.
    for bit in (0, 1, 2, 3, 252, 253, 254, 255):
        raw_list.append(to_le32(MAX_256 ^ (1 << bit)))
    # Vary the low 3 bits and top 2 bits of a fixed SHAKE-256 base.
    base = bytearray(shake("clamping base", 32))
    base[0] &= 0xF8
    base[31] &= 0x3F
    for lo in range(8):
        buf = bytearray(base)
        buf[0] |= lo
        raw_list.append(bytes(buf))
    for hi in (0x00, 0x40, 0x80, 0xC0):
        buf = bytearray(base)
        buf[31] |= hi
        raw_list.append(bytes(buf))
    for v in (L - 1, L, L + 1, (1 << 254) - 1, 1 << 254, (1 << 255) - 1):
        raw_list.append(to_le32(v))
    for i in range(13):
        raw_list.append(shake(f"clamping rand {i}", 32))
    assert len(raw_list) == 50
    out = []
    for idx, raw in enumerate(raw_list, 1):
        res = clamp_scalar(raw)
        out.append(f"K vx:clm:{idx} {raw.hex()} {s_hex(res)}")
    return out


def build_arithmetic():
    triples = []
    # Cover all 27 combinations of {0, 1, L - 1}.
    core = (0, 1, L - 1)
    for a in core:
        for b in core:
            for c in core:
                triples.append((a, b, c))
    triples.extend([
        (2, L - 2, 1),
        (L // 2, L // 2, 1),
        (L // 2 + 1, L // 2 + 1, L - 1),
        (1 << 252, 1 << 252, 1 << 252),
        ((1 << 252) - 1, (1 << 252) - 1, (1 << 252) - 1),
        (L - 1, 2, L - 1),
        (L - 2, L - 3, L - 4),
        (1 << 128, 1 << 128, 0),
        ((1 << 28) - 1, (1 << 28) - 1, (1 << 28) - 1),
        ((1 << 56) - 1, (1 << 84) - 1, (1 << 112) - 1),
        ((1 << 140) - 1, (1 << 168) - 1, (1 << 196) - 1),
        ((1 << 224) - 1, (1 << 251), L - 1),
        (123456789, 987654321, L - 19),
    ])
    for i in range(60):
        a = int.from_bytes(shake(f"arith {i} a", 32), "little") % L
        b = int.from_bytes(shake(f"arith {i} b", 32), "little") % L
        c = int.from_bytes(shake(f"arith {i} c", 32), "little") % L
        triples.append((a, b, c))
    assert len(triples) == 100
    out = []
    for idx, (a, b, c) in enumerate(triples, 1):
        add_v = (a + b) % L
        sub_v = (a - b) % L
        neg_v = (-a) % L
        mul_v = (a * b) % L
        ma_v = (a * b + c) % L
        out.append(
            f"A vx:ari:{idx} {s_hex(a)} {s_hex(b)} {s_hex(c)} "
            f"{s_hex(add_v)} {s_hex(sub_v)} {s_hex(neg_v)} {s_hex(mul_v)} {s_hex(ma_v)}"
        )
    return out


def build_radix16():
    vals = [
        0,
        1,
        7,
        8,
        9,
        15,
        16,
        127,
        128,
        255,
        256,
        (1 << 28) - 1,
        (1 << 128) - 1,
        1 << 251,
        (1 << 252) - 1,
        1 << 252,
        L - 16,
        L - 8,
        L - 2,
        L - 1,
    ]
    for i in range(30):
        vals.append(int.from_bytes(shake(f"radix16 {i}", 32), "little") % L)
    assert len(vals) == 50
    out = []
    for idx, v in enumerate(vals, 1):
        digits = signed_radix16(v)
        d_str = " ".join(str(d) for d in digits)
        out.append(f"R vx:r16:{idx} {s_hex(v)} {d_str}")
    return out


def build_naf():
    inputs = [
        0,
        1,
        2,
        3,
        (1 << 64) - 1,
        (1 << 128) - 1,
        (1 << 192) - 1,
        L - 1,
        L,
        1 << 254,
        (1 << 255) - 1,
    ]
    for i in range(5):
        b = bytearray(shake(f"naf {i}", 32))
        b[31] &= 0x7F
        inputs.append(int.from_bytes(b, "little"))
    assert len(inputs) == 16
    out = []
    idx = 0
    for v in inputs:
        raw = to_le32(v)
        for w in range(2, 9):
            idx += 1
            digits = width_w_naf(v, w)
            d_str = " ".join(str(d) for d in digits)
            out.append(f"N vx:naf:{idx} {raw.hex()} {w} {d_str}")
    assert len(out) == 112
    return out


def build_equal_base():
    # Use a SHAKE-256 scalar below 2^252 so flipping any bit in 0..251 stays canonical.
    b = bytearray(shake("equal base", 32))
    b[31] = 0
    val = int.from_bytes(b, "little")
    assert val < L
    return [f"Q vx:eq:1 {bytes(b).hex()}"]


def main():
    if len(sys.argv) != 1:
        sys.exit(__doc__)

    lines = [
        "# Test vectors for packages/vx_crypto/scalar25519.vx.",
        "# Generated by packages/vx_crypto/tests/vectors/scalar25519.py.",
        "#",
        "# Sources:",
        "# - Exact-integer Python arithmetic in scalar25519.py modulo L.",
        "# - SHAKE-256 of labeled strings for pseudo-random inputs.",
    ]

    lines.extend(build_canonical())
    lines.extend(build_uniform())
    lines.extend(build_clamping())
    lines.extend(build_arithmetic())
    lines.extend(build_radix16())
    lines.extend(build_naf())
    lines.extend(build_equal_base())

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
