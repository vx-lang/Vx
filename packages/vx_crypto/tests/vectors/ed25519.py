#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes packages/vx_crypto/tests/vectors/ed25519.txt for
tests/frontend/pass/packages/vx_crypto_ed25519.vx.

Usage:
  python3 -I ed25519.py --inputs DIR > ed25519.txt

DIR holds rfc8032.txt, the Wycheproof file ed25519_test.json and a file wycheproof-COMMIT
with the Wycheproof commit.

This script needs the Python package `cryptography` to cross-check each pure
Ed25519 signature of this project.

Sources:
- RFC 8032, sections 2, 5.1, 5.1.1 to 5.1.7, and 7.1 to 7.3 (`inputs/rfc8032.txt`).
- Wycheproof `ed25519_test.json` (`inputs/ed25519_test.json`, Apache-2.0,
  commit cb2308fa39a7451e03405ef4796d62dc9924d82d).
- Exact integer Python arithmetic in this script.
- SHAKE-256 with the prefix "vx_crypto ed25519 " for deterministic inputs.

Verification model (matching packages/vx_crypto/ed25519.vx):
- Checks [S]B = R + [k]A with no cofactor, with k = SHA-512(dom2 || R || A || M) mod L
  over the raw bytes of R and A as given.
- Refuses S >= L.
- Refuses any R that does not match the canonical encoding of [S]B - [k]A byte for byte.
- Accepts a public key A with a non-canonical encoding (y in [p, 2^255 - 1] mod p,
  or x = 0 with bit 255 set) and does not check the order of A or R.
- Error order: BadHashLength (ph), BadContextLength (ctx/ph), BadSignatureLength,
  BadPublicKeyLength, BadPublicKey, InvalidSignature.

Record format (one record per line, lowercase hex bytes, "-" for empty):
  S <group> <id> <mode> <seed_hex> <pk_hex> <ctx_hex> <msg_hex> <sig_hex>
    Sign-and-check vector. Mode is pure, ctx or ph.
    For ph, <msg_hex> holds the 64-byte SHA-512 hash (or raw msg for rfc8032:7.3).
  V <group> <id> <mode> <want> <pk_hex> <ctx_hex> <msg_hex> <sig_hex>
    Check-only vector. <want> is ok, bad_sig_len, bad_pk_len, bad_pk,
    bad_ctx_len, bad_hash_len or invalid_sig.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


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
DOM2_PREFIX = b"SigEd25519 no Ed25519 collisions"


def shake(label, n):
    """Returns n bytes from SHAKE-256 of the prefixed label."""
    return hashlib.shake_256(("vx_crypto ed25519 " + label).encode()).digest(n)


def fmt_hex(b):
    """Formats bytes as lowercase hex, or '-' when empty."""
    return b.hex() if b else "-"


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
    """Adds two affine points via extended formulas."""
    return ext_to_aff(ext_add(aff_to_ext(p1), aff_to_ext(p2)))


def aff_neg(pt):
    """Returns (-x mod p, y)."""
    return ((-pt[0]) % P, pt[1])


def aff_sub(p1, p2):
    """Returns p1 - p2 on edwards25519."""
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
    return ext_to_aff(acc)


def pt_encode(pt):
    """Encodes an affine point into its canonical 32-byte form (RFC 8032 section 5.1.2)."""
    x, y = pt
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
    """Decodes 32 bytes under the Vx decoding rules."""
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
    return (x, y)


def encode_raw(y_raw, sign):
    """Packs a 255-bit integer y_raw and a 1-bit sign into 32 little-endian bytes."""
    assert 0 <= y_raw < (1 << 255)
    assert sign in (0, 1)
    return (y_raw | (sign << 255)).to_bytes(32, "little")


def dom2(mode, ctx):
    """Builds dom2(phflag, ctx) per RFC 8032 sections 2 and 5.1."""
    if mode == "pure":
        return b""
    assert len(ctx) <= 255
    phflag = 1 if mode == "ph" else 0
    return DOM2_PREFIX + bytes([phflag, len(ctx)]) + ctx


def expand_seed(seed):
    """Derives (secret_scalar, nonce_prefix, public_bytes) from a 32-byte seed."""
    assert len(seed) == 32
    h = hashlib.sha512(seed).digest()
    clamped = bytearray(h[:32])
    clamped[0] &= 248
    clamped[31] &= 127
    clamped[31] |= 64
    s = int.from_bytes(clamped, "little") % L
    prefix = h[32:]
    pk = pt_encode(aff_mul(s, B_AFF))
    return s, prefix, pk


def ed_sign(seed, payload, mode="pure", ctx=b""):
    """Signs payload with Ed25519, Ed25519ctx or Ed25519ph (payload = PH(M))."""
    s, prefix, pk = expand_seed(seed)
    d2 = dom2(mode, ctx)
    r = int.from_bytes(hashlib.sha512(d2 + prefix + payload).digest(), "little") % L
    r_bytes = pt_encode(aff_mul(r, B_AFF))
    k = int.from_bytes(hashlib.sha512(d2 + r_bytes + pk + payload).digest(), "little") % L
    sig_s = (r + k * s) % L
    return pk, r_bytes + sig_s.to_bytes(32, "little")


def challenge_k(r_bytes, pk, payload, mode="pure", ctx=b""):
    """Computes k = SHA-512(dom2 || R || A || payload) mod L over raw bytes."""
    d2 = dom2(mode, ctx)
    return int.from_bytes(hashlib.sha512(d2 + r_bytes + pk + payload).digest(), "little") % L


def verify_model(pk, payload, sig, mode="pure", ctx=b""):
    """Models packages/vx_crypto/ed25519.vx verification and error precedence."""
    if mode == "ph" and len(payload) != 64:
        return "bad_hash_len"
    if mode in ("ctx", "ph") and len(ctx) > 255:
        return "bad_ctx_len"
    if len(sig) != 64:
        return "bad_sig_len"
    if len(pk) != 32:
        return "bad_pk_len"
    a_pt = pt_decode_model(pk)
    if a_pt is None:
        return "bad_pk"
    s_val = int.from_bytes(sig[32:], "little")
    if s_val >= L:
        return "invalid_sig"
    r_bytes = sig[:32]
    k = challenge_k(r_bytes, pk, payload, mode, ctx)
    check_pt = aff_sub(aff_mul(s_val, B_AFF), aff_mul(k, a_pt))
    if pt_encode(check_pt) != r_bytes:
        return "invalid_sig"
    return "ok"


def verify_cofactor_eq(pk, payload, sig, mode="pure", ctx=b""):
    """Checks the RFC 8032 cofactored equation [8][S]B = [8]R + [8][k]A (for assertions)."""
    if len(sig) != 64 or len(pk) != 32:
        return False
    a_pt = pt_decode_model(pk)
    r_pt = pt_decode_model(sig[:32])
    if a_pt is None or r_pt is None:
        return False
    s_val = int.from_bytes(sig[32:], "little")
    if s_val >= L:
        return False
    k = challenge_k(sig[:32], pk, payload, mode, ctx)
    lhs = aff_mul(8, aff_mul(s_val, B_AFF))
    rhs = aff_add(aff_mul(8, r_pt), aff_mul(8, aff_mul(k, a_pt)))
    return lhs == rhs


def check_cryptography_pure(seed, msg, pk, sig):
    """Cross-checks a pure Ed25519 key, signature and verification with `cryptography`."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key()
    assert pub.public_bytes_raw() == pk, "cryptography public key differs from Python"
    assert priv.sign(msg) == sig, "cryptography signature differs from Python"
    pub.verify(sig, msg)


def find_small_order_points():
    """Finds all 8 points T with [8]T = identity by projecting curve points via [L]P."""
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
                cur = ID_AFF
                order = 0
                for step in range(1, 9):
                    cur = aff_add(cur, t)
                    if cur == ID_AFF:
                        order = step
                        break
                found[enc] = (order, t)
        if len(found) == 8:
            break
    assert len(found) == 8
    ordered = sorted(found.items(), key=lambda kv: (kv[1][0], kv[0]))
    return [(order, pt, enc) for enc, (order, pt) in ordered]


def all_non_canonical_encodings():
    """Returns all 26 non-canonical 32-byte point encodings on edwards25519."""
    out = []
    for k in range(19):
        if sqrt_y_to_x(k) is not None:
            for sign in (0, 1):
                raw = encode_raw(P + k, sign)
                pt = pt_decode_model(raw)
                canon = pt_encode(pt)
                assert raw != canon
                out.append((f"gep{k}s{sign}", raw, pt, canon))
    for name, y_val in (("y1s1", 1), ("ym1s1", P - 1)):
        raw = encode_raw(y_val, 1)
        pt = pt_decode_model(raw)
        canon = pt_encode(pt)
        assert raw != canon
        out.append((name, raw, pt, canon))
    assert len(out) == 26
    return out


def parse_rfc8032(rfc_path):
    """Parses RFC 8032 sections 7.1 (5), 7.2 (4) and 7.3 (1) directly from rfc8032.txt."""
    text = rfc_path.read_text(encoding="utf-8")
    sec_start = text.rindex("\n7.1.  Test Vectors for Ed25519\n")
    sec_end = text.rindex("\n7.4.  Test Vectors for Ed448\n")
    chunk = text[sec_start:sec_end]

    # Drop RFC page headers, page footers and form-feed lines.
    clean_lines = []
    for line in chunk.splitlines():
        s = line.strip()
        if not s or "\x0c" in line:
            continue
        if s.startswith("Josefsson & Liusvaara") or s.startswith("RFC 8032"):
            continue
        if re.match(r"^7\.[123]\.\s+Test Vectors", s):
            continue
        clean_lines.append(s)

    vectors = []
    cur = None
    field = None
    hex_re = re.compile(r"^[0-9a-fA-F]+$")

    for s in clean_lines:
        if s.startswith("-----"):
            if cur is not None:
                vectors.append(cur)
                cur = None
            name = s[5:].strip()
            if name:
                cur = {"name": name, "alg": "", "sk": "", "pk": "", "msg": "", "msg_len": None, "ctx": "", "sig": ""}
                field = None
            continue
        if cur is None:
            continue
        if s == "ALGORITHM:":
            field = "alg"
        elif s == "SECRET KEY:":
            field = "sk"
        elif s == "PUBLIC KEY:":
            field = "pk"
        elif s.startswith("MESSAGE"):
            m = re.search(r"\(length\s+(\d+)\s+bytes?\):", s)
            assert m, f"unexpected MESSAGE header: {s}"
            cur["msg_len"] = int(m.group(1))
            field = "msg"
        elif s == "CONTEXT:":
            field = "ctx"
        elif s == "SIGNATURE:":
            field = "sig"
        elif field == "alg":
            cur["alg"] = s
            field = None
        elif field in ("sk", "pk", "msg", "ctx", "sig") and hex_re.match(s):
            cur[field] += s.lower()

    if cur is not None:
        vectors.append(cur)

    # Check exact counts: 5 Ed25519, 4 Ed25519ctx, 1 Ed25519ph.
    algs = [v["alg"] for v in vectors]
    assert algs.count("Ed25519") == 5, f"expected 5 Ed25519 vectors, got {algs.count('Ed25519')}"
    assert algs.count("Ed25519ctx") == 4, f"expected 4 Ed25519ctx vectors, got {algs.count('Ed25519ctx')}"
    assert algs.count("Ed25519ph") == 1, f"expected 1 Ed25519ph vector, got {algs.count('Ed25519ph')}"

    parsed = []
    for v in vectors:
        sk = bytes.fromhex(v["sk"])
        pk = bytes.fromhex(v["pk"])
        msg = bytes.fromhex(v["msg"])
        ctx = bytes.fromhex(v["ctx"])
        sig = bytes.fromhex(v["sig"])
        assert len(msg) == v["msg_len"], f"length mismatch in {v['name']}"
        mode = {"Ed25519": "pure", "Ed25519ctx": "ctx", "Ed25519ph": "ph"}[v["alg"]]
        parsed.append((v["name"], mode, sk, pk, ctx, msg, sig))
    return parsed


def find_msg_with_torsion_target(r_bytes, a_bytes, a_torsion, target_pt, match_eq, label, mode="pure", ctx=b""):
    """Finds a short deterministic message M where ([k]a_torsion == target_pt) == match_eq."""
    ctr = 0
    while True:
        payload = f"{label}:{ctr}".encode()
        if mode == "ph":
            payload = hashlib.sha512(payload).digest()
        k = challenge_k(r_bytes, a_bytes, payload, mode, ctx)
        kt = aff_mul(k % 8, a_torsion)
        if (kt == target_pt) == match_eq:
            return payload, k
        ctr += 1


def main():
    parser = argparse.ArgumentParser(description="Generate Ed25519 test vectors.")
    parser.add_argument("--inputs", type=str, required=True, help="Directory with RFC 8032 and Wycheproof inputs.")
    args = parser.parse_args()

    inputs_dir = Path(args.inputs)
    wp_commit = (inputs_dir / "wycheproof-COMMIT").read_text(encoding="utf-8").strip()

    torsion = find_small_order_points()
    torsion_pts = [pt for _o, pt, _e in torsion]
    torsion_set = set(torsion_pts)
    non_canon_all = all_non_canonical_encodings()
    non_canon_small = [item for item in non_canon_all if item[2] in torsion_set]
    non_canon_other = [item for item in non_canon_all if item[2] not in torsion_set]
    assert len(non_canon_small) == 6
    assert len(non_canon_other) == 20

    # All 14 small-order encodings: 8 canonical followed by 6 non-canonical.
    small_a_encs = [
        (f"c_o{order}_{i}", enc, pt)
        for i, (order, pt, enc) in enumerate(torsion)
    ] + [
        (f"nc_{tag}", raw, pt)
        for tag, raw, pt, _canon in non_canon_small
    ]
    assert len(small_a_encs) == 14

    lines = [
        "# Test vectors for packages/vx_crypto/ed25519.vx.",
        "# Generated by packages/vx_crypto/tests/vectors/ed25519.py.",
        "#",
        "# Sources:",
        "# - RFC 8032, sections 2, 5.1, 5.1.1 to 5.1.7, and 7.1 to 7.3.",
        f"# - Wycheproof ed25519_test.json (Apache-2.0, commit {wp_commit}).",
        "# - Exact integer Python arithmetic in ed25519.py.",
        "# - SHAKE-256 with prefix \"vx_crypto ed25519 \" for inputs.",
    ]

    # 1. RFC 8032 sections 7.1 (5), 7.2 (4) and 7.3 (1).
    rfc_vectors = parse_rfc8032(inputs_dir / "rfc8032.txt")
    for idx, (name, mode, sk, pk, ctx, msg, sig) in enumerate(rfc_vectors):
        payload = hashlib.sha512(msg).digest() if mode == "ph" else msg
        got_pk, got_sig = ed_sign(sk, payload, mode, ctx)
        assert got_pk == pk, f"RFC 8032 public key mismatch on {name}"
        assert got_sig == sig, f"RFC 8032 signature mismatch on {name}"
        assert verify_model(pk, payload, sig, mode, ctx) == "ok"
        if mode == "pure":
            check_cryptography_pure(sk, msg, pk, sig)
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
        lines.append(
            f"S rfc8032 rfc8032:{idx + 1}_{slug} {mode} {fmt_hex(sk)} {fmt_hex(pk)} "
            f"{fmt_hex(ctx)} {fmt_hex(payload)} {fmt_hex(sig)}"
        )

    # 2. Wycheproof ed25519_test.json (all 210 cases).
    wp_data = json.loads((inputs_dir / "ed25519_test.json").read_text(encoding="utf-8"))
    wp_count = 0
    for grp in wp_data["testGroups"]:
        pk = bytes.fromhex(grp["publicKey"]["pk"])
        for tc in grp["tests"]:
            tc_id = tc["tcId"]
            msg = bytes.fromhex(tc["msg"])
            sig = bytes.fromhex(tc["sig"])
            wp_res = tc["result"]
            want = verify_model(pk, msg, sig, "pure", b"")
            if wp_res == "valid":
                assert want == "ok", f"Wycheproof valid tcId {tc_id} gave {want}"
            elif wp_res == "invalid":
                assert want != "ok", f"Wycheproof invalid tcId {tc_id} gave ok"
            elif wp_res == "acceptable":
                assert want == "ok", f"Wycheproof acceptable tcId {tc_id} gave {want}"
            else:
                sys.exit(f"unexpected Wycheproof result {wp_res} at tcId {tc_id}")
            lines.append(
                f"V wycheproof wp:{tc_id} pure {want} {fmt_hex(pk)} - {fmt_hex(msg)} {fmt_hex(sig)}"
            )
            wp_count += 1
    assert wp_count == wp_data["numberOfTests"]

    # 3. Own pure Ed25519 signatures (128 cases, lengths 0 to 1536, cross-checked).
    pure_lengths = [
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33,
        47, 48, 55, 56, 57, 63, 64, 65, 79, 80, 95, 96, 110, 111, 112, 113,
        118, 119, 120, 121, 126, 127, 128, 129, 130, 144, 160, 191, 192, 193, 200, 223,
        224, 239, 240, 254, 255, 256, 257, 270, 300, 319, 320, 321, 350, 383, 384, 385,
        400, 447, 448, 449, 480, 500, 511, 512, 513, 550, 575, 576, 577, 600, 639, 640,
        641, 680, 700, 720, 750, 767, 768, 769, 800, 831, 832, 833, 860, 895, 896, 897,
        920, 959, 960, 961, 990, 999, 1000, 1001, 1008, 1015, 1020, 1022, 1023, 1024, 1025, 1026,
        1040, 1055, 1056, 1088, 1100, 1120, 1151, 1152, 1153, 1200, 1279, 1280, 1281, 1350, 1408, 1536,
    ]
    assert len(pure_lengths) == 128
    own_pure_samples = []
    for i, n in enumerate(pure_lengths):
        seed = shake(f"own_pure {i} seed", 32)
        msg = shake(f"own_pure {i} msg", n)
        pk, sig = ed_sign(seed, msg, "pure", b"")
        assert verify_model(pk, msg, sig, "pure", b"") == "ok"
        check_cryptography_pure(seed, msg, pk, sig)
        own_pure_samples.append((seed, pk, msg, sig))
        lines.append(
            f"S own_pure pure:{i + 1}_len{n} pure {fmt_hex(seed)} {fmt_hex(pk)} - {fmt_hex(msg)} {fmt_hex(sig)}"
        )

    # 4. Own Ed25519ctx signatures (28 cases, covering context lengths 0, 1, 128, 254, 255).
    ctx_specs = [
        (0, 0), (0, 1), (0, 32), (0, 128), (0, 254), (0, 255),
        (1, 0), (1, 1), (1, 128), (1, 254), (1, 255),
        (16, 2), (32, 7), (63, 15), (64, 31), (65, 32),
        (111, 63), (112, 64), (127, 127), (128, 128), (129, 129),
        (255, 200), (256, 254), (512, 255), (1000, 128), (1024, 255),
        (1050, 0), (1050, 1),
    ]
    assert len(ctx_specs) == 28
    for i, (mlen, clen) in enumerate(ctx_specs):
        seed = shake(f"own_ctx {i} seed", 32)
        msg = shake(f"own_ctx {i} msg", mlen)
        ctx = shake(f"own_ctx {i} ctx", clen)
        pk, sig = ed_sign(seed, msg, "ctx", ctx)
        assert verify_model(pk, msg, sig, "ctx", ctx) == "ok"
        lines.append(
            f"S own_ctx ctx:{i + 1}_m{mlen}_c{clen} ctx {fmt_hex(seed)} {fmt_hex(pk)} "
            f"{fmt_hex(ctx)} {fmt_hex(msg)} {fmt_hex(sig)}"
        )

    # 5. Own Ed25519ph signatures (28 cases, covering context lengths 0, 1, 128, 254, 255).
    for i, (mlen, clen) in enumerate(ctx_specs):
        seed = shake(f"own_ph {i} seed", 32)
        raw_msg = shake(f"own_ph {i} msg", mlen)
        digest = hashlib.sha512(raw_msg).digest()
        ctx = shake(f"own_ph {i} ctx", clen)
        pk, sig = ed_sign(seed, digest, "ph", ctx)
        assert verify_model(pk, digest, sig, "ph", ctx) == "ok"
        lines.append(
            f"S own_ph ph:{i + 1}_m{mlen}_c{clen} ph {fmt_hex(seed)} {fmt_hex(pk)} "
            f"{fmt_hex(ctx)} {fmt_hex(digest)} {fmt_hex(sig)}"
        )

    # Prepare base keys for mathematical edge cases.
    base_keys = []
    for i in range(8):
        seed = shake(f"edge_key {i}", 32)
        s_val, _pref, pk = expand_seed(seed)
        base_keys.append((seed, s_val, aff_mul(s_val, B_AFF), pk))

    edge_count = 0

    def emit_edge(group, label, pk, msg, sig, mode="pure", ctx=b"", want_override=None):
        nonlocal edge_count
        want = verify_model(pk, msg, sig, mode, ctx)
        if want_override is not None:
            assert want == want_override, f"{group}/{label}: expected {want_override}, got {want}"
        lines.append(
            f"V {group} {label} {mode} {want} {fmt_hex(pk)} {fmt_hex(ctx)} {fmt_hex(msg)} {fmt_hex(sig)}"
        )
        edge_count += 1

    # 6. Edge group: edge_small_a (142 cases).
    # Small-order public keys A (all 8 canonical + 6 non-canonical encodings).
    # 6a. R = identity, S = 0, [k]A = identity -> valid (14 cases).
    for idx, (tag, a_bytes, a_pt) in enumerate(small_a_encs):
        r_bytes = pt_encode(ID_AFF)
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"sa_id0_{idx}")
        emit_edge("edge_small_a", f"small_a:{tag}_r0_s0_valid", a_bytes, msg, r_bytes + (0).to_bytes(32, "little"), want_override="ok")

    # 6b. R = small-order point T_j, S = 0, [k]A = -T_j -> valid (14 cases).
    for idx, (tag, a_bytes, a_pt) in enumerate(small_a_encs):
        t_j = ID_AFF if a_pt == ID_AFF else aff_neg(a_pt)
        r_bytes = pt_encode(t_j)
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, aff_neg(t_j), True, f"sa_rt0_{idx}")
        emit_edge("edge_small_a", f"small_a:{tag}_rt_s0_valid", a_bytes, msg, r_bytes + (0).to_bytes(32, "little"), want_override="ok")

    # 6c. R = [r]B, S = r, [k]A = identity -> valid (14 cases).
    for idx, (tag, a_bytes, a_pt) in enumerate(small_a_encs):
        r_sc = (int.from_bytes(shake(f"sa_r {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"sa_rb_{idx}")
        emit_edge("edge_small_a", f"small_a:{tag}_rb_sr_valid", a_bytes, msg, r_bytes + r_sc.to_bytes(32, "little"), want_override="ok")

    # 6d. R = [r]B + T_j (mixed-order R), S = r, T_j = -[k]A -> valid (10 cases for non-identity A).
    non_id_small_a = [(tag, a_bytes, a_pt) for tag, a_bytes, a_pt in small_a_encs if a_pt != ID_AFF]
    assert len(non_id_small_a) == 10
    for idx, (tag, a_bytes, a_pt) in enumerate(non_id_small_a):
        r_sc = (int.from_bytes(shake(f"sa_rmix {idx}", 64), "little") % (L - 2)) + 1
        t_j = aff_neg(a_pt)
        r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), t_j))
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, aff_neg(t_j), True, f"sa_rmix_{idx}")
        emit_edge("edge_small_a", f"small_a:{tag}_rmix_valid", a_bytes, msg, r_bytes + r_sc.to_bytes(32, "little"), want_override="ok")

    # 6e. Cofactor-valid, cofactorless-invalid with S = 0 and small-order R (24 cases).
    for idx in range(24):
        tag, a_bytes, a_pt = non_id_small_a[idx % len(non_id_small_a)]
        t_j = torsion_pts[idx % 8]
        r_bytes = pt_encode(t_j)
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, aff_neg(t_j), False, f"sa_cf0_{idx}")
        sig = r_bytes + (0).to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, msg, sig)
        emit_edge("edge_small_a", f"small_a:{tag}_cf_only_s0_{idx}", a_bytes, msg, sig, want_override="invalid_sig")

    # 6f. Cofactor-valid, cofactorless-invalid with S = r and R = [r]B or [r]B + T_j (24 cases).
    for idx in range(24):
        tag, a_bytes, a_pt = non_id_small_a[idx % len(non_id_small_a)]
        r_sc = (int.from_bytes(shake(f"sa_cfr {idx}", 64), "little") % (L - 2)) + 1
        t_j = ID_AFF if idx % 2 == 0 else torsion_pts[1 + (idx % 7)]
        r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), t_j))
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, aff_neg(t_j), False, f"sa_cfr_{idx}")
        sig = r_bytes + r_sc.to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, msg, sig)
        emit_edge("edge_small_a", f"small_a:{tag}_cf_only_sr_{idx}", a_bytes, msg, sig, want_override="invalid_sig")

    # 6g. S = L - 1 valid with small-order A (14 cases).
    for idx, (tag, a_bytes, a_pt) in enumerate(small_a_encs):
        r_bytes = pt_encode(aff_mul(L - 1, B_AFF))
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"sa_lm1_{idx}")
        emit_edge("edge_small_a", f"small_a:{tag}_s_lm1_valid", a_bytes, msg, r_bytes + (L - 1).to_bytes(32, "little"), want_override="ok")

    # 6h. Wrong S (r + 1 mod L) with small-order A (14 cases).
    for idx, (tag, a_bytes, a_pt) in enumerate(small_a_encs):
        r_sc = (int.from_bytes(shake(f"sa_ws {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"sa_ws_{idx}")
        bad_s = (r_sc + 1) % L
        emit_edge("edge_small_a", f"small_a:{tag}_wrong_s", a_bytes, msg, r_bytes + bad_s.to_bytes(32, "little"), want_override="invalid_sig")

    # 6i. Non-canonical R encoding exact point [S]B - [k]A with small-order A (14 cases).
    for idx, (tag, a_bytes, a_pt) in enumerate(small_a_encs):
        # Pick one of the 3 non-canonical encodings of identity (0, 1).
        nc_tag, r_nc, r_pt, _rc = non_canon_small[idx % 3 if a_pt == ID_AFF else (2 + (idx % 4))]
        # Keep -[k]A == r_pt reachable. Fall back to non-canonical identity otherwise.
        if a_pt == ID_AFF or (r_pt != ID_AFF and r_pt != a_pt and aff_neg(r_pt) != a_pt):
            nc_tag, r_nc, r_pt, _rc = [x for x in non_canon_small if x[2] == ID_AFF][idx % 3]
        msg, _k = find_msg_with_torsion_target(r_nc, a_bytes, a_pt, aff_neg(r_pt), True, f"sa_ncr_{idx}")
        sig = r_nc + (0).to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, msg, sig)
        emit_edge("edge_small_a", f"small_a:{tag}_noncanon_r_{nc_tag}", a_bytes, msg, sig, want_override="invalid_sig")

    # 7. Edge group: edge_mixed_a (154 cases).
    # Mixed-order public keys A = [s]B + T for all 7 non-identity torsion points T.
    mixed_keys = []
    for i in range(7):
        _seed, s_val, a_prime, _pk = base_keys[i % len(base_keys)]
        t_pt = torsion_pts[1 + i]
        a_mix = aff_add(a_prime, t_pt)
        mixed_keys.append((i + 1, s_val, t_pt, a_mix, pt_encode(a_mix)))

    # 7a. R = [r]B, order(T) | k, S = (r + k * s) mod L -> valid (35 cases).
    for idx in range(35):
        ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx % 7]
        r_sc = (int.from_bytes(shake(f"ma_ok {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        msg, k = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, ID_AFF, True, f"ma_ok_{idx}")
        sig_s = (r_sc + k * s_val) % L
        emit_edge("edge_mixed_a", f"mixed_a:t{ti}_rb_valid_{idx}", a_bytes, msg, r_bytes + sig_s.to_bytes(32, "little"), want_override="ok")

    # 7b. R = [r]B + U (U != O), U = -[k]T, S = (r + k * s) mod L -> valid (35 cases).
    for idx in range(35):
        ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx % 7]
        r_sc = (int.from_bytes(shake(f"ma_rm {idx}", 64), "little") % (L - 2)) + 1
        u_pt = aff_neg(t_pt)
        r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
        msg, k = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, aff_neg(u_pt), True, f"ma_rm_{idx}")
        sig_s = (r_sc + k * s_val) % L
        emit_edge("edge_mixed_a", f"mixed_a:t{ti}_rmix_valid_{idx}", a_bytes, msg, r_bytes + sig_s.to_bytes(32, "little"), want_override="ok")

    # 7c. R = [r]B, order(T) does not divide k -> cofactor accepts, cofactorless refuses (35 cases).
    for idx in range(35):
        ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx % 7]
        r_sc = (int.from_bytes(shake(f"ma_cf {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        msg, k = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, ID_AFF, False, f"ma_cf_{idx}")
        sig_s = (r_sc + k * s_val) % L
        sig = r_bytes + sig_s.to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, msg, sig)
        emit_edge("edge_mixed_a", f"mixed_a:t{ti}_rb_cf_only_{idx}", a_bytes, msg, sig, want_override="invalid_sig")

    # 7d. R = [r]B + U, U != -[k]T -> cofactor accepts, cofactorless refuses (21 cases).
    for idx in range(21):
        ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx % 7]
        r_sc = (int.from_bytes(shake(f"ma_cf2 {idx}", 64), "little") % (L - 2)) + 1
        u_pt = torsion_pts[1 + ((idx + 2) % 7)]
        r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
        msg, k = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, aff_neg(u_pt), False, f"ma_cf2_{idx}")
        sig_s = (r_sc + k * s_val) % L
        sig = r_bytes + sig_s.to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, msg, sig)
        emit_edge("edge_mixed_a", f"mixed_a:t{ti}_rmix_cf_only_{idx}", a_bytes, msg, sig, want_override="invalid_sig")

    # 7e. Mixed-order A with bad S values: S + L, S = L, S = 0, and wrong S (28 cases).
    for idx in range(7):
        ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx]
        r_sc = (int.from_bytes(shake(f"ma_se {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        msg, k = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, ID_AFF, True, f"ma_se_{idx}")
        sig_s = (r_sc + k * s_val) % L
        emit_edge("edge_mixed_a", f"mixed_a:t{ti}_s_plus_l", a_bytes, msg, r_bytes + (sig_s + L).to_bytes(32, "little"), want_override="invalid_sig")
        emit_edge("edge_mixed_a", f"mixed_a:t{ti}_s_eq_l", a_bytes, msg, r_bytes + L.to_bytes(32, "little"), want_override="invalid_sig")
        emit_edge("edge_mixed_a", f"mixed_a:t{ti}_s_0_bad", a_bytes, msg, r_bytes + (0).to_bytes(32, "little"), want_override="invalid_sig")
        emit_edge("edge_mixed_a", f"mixed_a:t{ti}_s_wrong", a_bytes, msg, r_bytes + ((sig_s + 1) % L).to_bytes(32, "little"), want_override="invalid_sig")

    # 8. Edge group: edge_noncanon_a (124 cases).
    # All 26 non-canonical public key encodings on edwards25519.
    # 8a. All 6 non-canonical small-order A with valid signatures (36 cases: 6 each).
    for idx, (tag, a_nc, a_pt, a_canon) in enumerate(non_canon_small):
        # 1: R = O, S = 0.
        r0 = pt_encode(ID_AFF)
        m1, _k = find_msg_with_torsion_target(r0, a_nc, a_pt, ID_AFF, True, f"nca_v1_{idx}")
        emit_edge("edge_noncanon_a", f"noncanon_a:{tag}_valid_r0_s0", a_nc, m1, r0 + (0).to_bytes(32, "little"), want_override="ok")
        # 2 & 3: R = [r]B, S = r (two different r).
        for j in range(2):
            r_sc = (int.from_bytes(shake(f"nca_v2 {idx} {j}", 64), "little") % (L - 2)) + 1
            rb = pt_encode(aff_mul(r_sc, B_AFF))
            m2, _k = find_msg_with_torsion_target(rb, a_nc, a_pt, ID_AFF, True, f"nca_v2_{idx}_{j}")
            emit_edge("edge_noncanon_a", f"noncanon_a:{tag}_valid_rb_{j}", a_nc, m2, rb + r_sc.to_bytes(32, "little"), want_override="ok")
        # 4 & 5: R = [r]B + (-A) (or [r]B for identity), S = r.
        for j in range(2):
            r_sc = (int.from_bytes(shake(f"nca_v3 {idx} {j}", 64), "little") % (L - 2)) + 1
            u_pt = ID_AFF if a_pt == ID_AFF else aff_neg(a_pt)
            rb = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
            m3, _k = find_msg_with_torsion_target(rb, a_nc, a_pt, aff_neg(u_pt), True, f"nca_v3_{idx}_{j}")
            emit_edge("edge_noncanon_a", f"noncanon_a:{tag}_valid_rmix_{j}", a_nc, m3, rb + r_sc.to_bytes(32, "little"), want_override="ok")
        # 6: R = [L - 1]B, S = L - 1.
        rl = pt_encode(aff_mul(L - 1, B_AFF))
        m4, _k = find_msg_with_torsion_target(rl, a_nc, a_pt, ID_AFF, True, f"nca_v4_{idx}")
        emit_edge("edge_noncanon_a", f"noncanon_a:{tag}_valid_s_lm1", a_nc, m4, rl + (L - 1).to_bytes(32, "little"), want_override="ok")

    # 8b. Non-canonical small-order A where k hashes canonical A instead of raw A_nc (18 cases).
    # For order > 1 (y=p s0, y=p s1, y=p-1 s1), find M where k(A_canon) hits identity but k(A_nc) does not.
    non_id_nc_small = [item for item in non_canon_small if item[2] != ID_AFF]
    assert len(non_id_nc_small) == 3
    for idx in range(18):
        tag, a_nc, a_pt, a_canon = non_id_nc_small[idx % 3]
        r_sc = (int.from_bytes(shake(f"nca_h {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        ctr = 0
        while True:
            msg = f"nca_raw_hash:{idx}:{ctr}".encode()
            k_canon = challenge_k(r_bytes, a_canon, msg)
            k_nc = challenge_k(r_bytes, a_nc, msg)
            if aff_mul(k_canon % 8, a_pt) == ID_AFF and aff_mul(k_nc % 8, a_pt) != ID_AFF:
                break
            ctr += 1
        sig = r_bytes + r_sc.to_bytes(32, "little")
        assert verify_model(a_canon, msg, sig) == "ok"
        emit_edge("edge_noncanon_a", f"noncanon_a:{tag}_hash_uses_raw_a_{idx}", a_nc, msg, sig, want_override="invalid_sig")

    # 8c. Cofactor-valid, cofactorless-invalid with non-canonical small-order A (18 cases).
    for idx in range(18):
        tag, a_nc, a_pt, _ac = non_id_nc_small[idx % 3]
        r_sc = (int.from_bytes(shake(f"nca_cf {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        msg, _k = find_msg_with_torsion_target(r_bytes, a_nc, a_pt, ID_AFF, False, f"nca_cf_{idx}")
        sig = r_bytes + r_sc.to_bytes(32, "little")
        assert verify_cofactor_eq(a_nc, msg, sig)
        emit_edge("edge_noncanon_a", f"noncanon_a:{tag}_cf_only_{idx}", a_nc, msg, sig, want_override="invalid_sig")

    # 8d. All 26 non-canonical A with bad sig (S = 1) and S = L: must return InvalidSignature, not BadPublicKey (52 cases).
    for idx, (tag, a_nc, _a_pt, _ac) in enumerate(non_canon_all):
        r_bytes = pt_encode(B_AFF)
        msg = shake(f"nca_decode {idx}", 16)
        emit_edge("edge_noncanon_a", f"noncanon_a:{tag}_decodes_bad_s1", a_nc, msg, r_bytes + (2).to_bytes(32, "little"), want_override="invalid_sig")
        emit_edge("edge_noncanon_a", f"noncanon_a:{tag}_decodes_s_eq_l", a_nc, msg, r_bytes + L.to_bytes(32, "little"), want_override="invalid_sig")

    # 9. Edge group: edge_r (148 cases).
    # Small-order R, non-canonical R, and off-curve R.
    # 9a. R = identity with prime-order A, S = (k * s) mod L -> valid (16 cases).
    for idx in range(16):
        _seed, s_val, _ap, a_bytes = base_keys[idx % len(base_keys)]
        r_bytes = pt_encode(ID_AFF)
        msg = shake(f"er_id {idx}", 8 + idx)
        k = challenge_k(r_bytes, a_bytes, msg)
        sig_s = (k * s_val) % L
        emit_edge("edge_r", f"edge_r:id_prime_a_valid_{idx}", a_bytes, msg, r_bytes + sig_s.to_bytes(32, "little"), want_override="ok")

    # 9b. Non-identity small-order R (order 2, 4, 8) with mixed-order A, R = -[k]T -> valid (28 cases).
    for idx in range(28):
        ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx % 7]
        r_pt = aff_neg(t_pt)
        r_bytes = pt_encode(r_pt)
        msg, k = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, aff_neg(r_pt), True, f"er_sm_ok_{idx}")
        sig_s = (k * s_val) % L
        emit_edge("edge_r", f"edge_r:small_r_t{ti}_valid_{idx}", a_bytes, msg, r_bytes + sig_s.to_bytes(32, "little"), want_override="ok")

    # 9c. Non-identity small-order R (order 2, 4, 8) with prime-order A, S = (k * s) mod L -> cofactor-only invalid (28 cases).
    for idx in range(28):
        _seed, s_val, _ap, a_bytes = base_keys[idx % len(base_keys)]
        r_pt = torsion_pts[1 + (idx % 7)]
        r_bytes = pt_encode(r_pt)
        msg = shake(f"er_sm_cf {idx}", 12)
        k = challenge_k(r_bytes, a_bytes, msg)
        sig_s = (k * s_val) % L
        sig = r_bytes + sig_s.to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, msg, sig)
        emit_edge("edge_r", f"edge_r:small_r_prime_a_cf_only_{idx}", a_bytes, msg, sig, want_override="invalid_sig")

    # 9d. Point-equal-but-non-canonical R across all 6 non-canonical small-order encodings (36 cases).
    # In every case, decode(R_nc) == [S]B - [k]A holds as curve points, so only byte comparison refuses it.
    id_nc_list = [item for item in non_canon_small if item[2] == ID_AFF]
    assert len(id_nc_list) == 3
    # 12 cases with prime-order A and the 3 non-canonical encodings of identity (0, 1).
    for idx in range(12):
        _seed, s_val, _ap, a_bytes = base_keys[idx % len(base_keys)]
        nc_tag, r_nc, r_pt, r_canon = id_nc_list[idx % 3]
        msg = shake(f"er_nc_p {idx}", 10)
        k = challenge_k(r_nc, a_bytes, msg)
        sig_s = (k * s_val) % L
        assert aff_sub(aff_mul(sig_s, B_AFF), aff_mul(k, pt_decode_model(a_bytes))) == r_pt
        emit_edge("edge_r", f"edge_r:noncanon_r_{nc_tag}_prime_a_{idx}", a_bytes, msg, r_nc + sig_s.to_bytes(32, "little"), want_override="invalid_sig")
    # 24 cases across ALL 6 non-canonical small-order R_nc with matching mixed-order or small-order A.
    for idx in range(24):
        nc_tag, r_nc, r_pt, r_canon = non_canon_small[idx % 6]
        if r_pt == ID_AFF:
            # Pair with mixed-order A and force [k]T = O.
            _ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx % 7]
            msg, k = find_msg_with_torsion_target(r_nc, a_bytes, t_pt, ID_AFF, True, f"er_nc_m0_{idx}")
            sig_s = (k * s_val) % L
        else:
            # Find the mixed-order key whose torsion point is -r_pt.
            match_mk = [mk for mk in mixed_keys if mk[2] == aff_neg(r_pt)][0]
            _ti, s_val, t_pt, _am, a_bytes = match_mk
            msg, k = find_msg_with_torsion_target(r_nc, a_bytes, t_pt, aff_neg(r_pt), True, f"er_nc_m_{idx}")
            sig_s = (k * s_val) % L
        assert aff_sub(aff_mul(sig_s, B_AFF), aff_mul(k, pt_decode_model(a_bytes))) == r_pt
        emit_edge("edge_r", f"edge_r:noncanon_r_{nc_tag}_exact_pt_{idx}", a_bytes, msg, r_nc + sig_s.to_bytes(32, "little"), want_override="invalid_sig")

    # 9e. Remaining 20 non-canonical R encodings (y >= p, non-torsion) -> invalid_sig (20 cases).
    for idx, (nc_tag, r_nc, _r_pt, _rc) in enumerate(non_canon_other):
        _seed, s_val, _ap, a_bytes = base_keys[idx % len(base_keys)]
        msg = shake(f"er_nc_o {idx}", 16)
        k = challenge_k(r_nc, a_bytes, msg)
        sig_s = (k * s_val) % L
        emit_edge("edge_r", f"edge_r:noncanon_r_{nc_tag}_other", a_bytes, msg, r_nc + sig_s.to_bytes(32, "little"), want_override="invalid_sig")

    # 9f. Off-curve R bytes (10 canonical y off-curve + 10 y >= p off-curve) -> invalid_sig (20 cases).
    off_curve_r = []
    for k_off in range(19):
        if sqrt_y_to_x(k_off) is None:
            for sign in (0, 1):
                if len(off_curve_r) < 10:
                    off_curve_r.append((f"gep{k_off}s{sign}", encode_raw(P + k_off, sign)))
    ctr = 0
    while len(off_curve_r) < 20:
        cand = shake(f"er_off {ctr}", 32)
        ctr += 1
        y_raw = int.from_bytes(cand, "little") & ((1 << 255) - 1)
        if y_raw < P and pt_decode_model(cand) is None:
            off_curve_r.append((f"canon{ctr}", cand))
    for idx, (tag, r_bad) in enumerate(off_curve_r):
        _seed, _s, _ap, a_bytes = base_keys[idx % len(base_keys)]
        msg = shake(f"er_off_m {idx}", 8)
        emit_edge("edge_r", f"edge_r:off_curve_{tag}", a_bytes, msg, r_bad + (1).to_bytes(32, "little"), want_override="invalid_sig")

    # 10. Edge group: edge_s (128 cases).
    # Covers S at 0, 1, L - 1, L, L + 1, 2^255 - 1, high-bit S, and S + m * L.
    id_bytes = pt_encode(ID_AFF)
    max_255 = (1 << 255) - 1
    max_256 = (1 << 256) - 1

    # 10a. Valid S = 0 (16 cases: identity A, non-canon identity A, and small-order A).
    for idx in range(16):
        tag, a_bytes, a_pt = small_a_encs[idx % len(small_a_encs)]
        r_bytes = pt_encode(ID_AFF)
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"es_0_{idx}")
        emit_edge("edge_s", f"edge_s:s0_valid_{tag}_{idx}", a_bytes, msg, r_bytes + (0).to_bytes(32, "little"), want_override="ok")

    # 10b. Valid S = L - 1 (16 cases: identity A and small-order A).
    for idx in range(16):
        tag, a_bytes, a_pt = small_a_encs[idx % len(small_a_encs)]
        r_bytes = pt_encode(aff_mul(L - 1, B_AFF))
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"es_lm1_{idx}")
        emit_edge("edge_s", f"edge_s:s_lm1_valid_{tag}_{idx}", a_bytes, msg, r_bytes + (L - 1).to_bytes(32, "little"), want_override="ok")

    # 10c. Valid S in {1, 2, L - 2, 2^252} (12 cases).
    valid_edge_s = [1, 2, 3, 7, 8, 15, 16, 1 << 64, 1 << 128, 1 << 252, L - 3, L - 2]
    for idx, sv in enumerate(valid_edge_s):
        tag, a_bytes, a_pt = small_a_encs[idx % len(small_a_encs)]
        r_bytes = pt_encode(aff_mul(sv, B_AFF))
        msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"es_v_{idx}")
        emit_edge("edge_s", f"edge_s:s_edge_valid_{idx}", a_bytes, msg, r_bytes + sv.to_bytes(32, "little"), want_override="ok")

    # 10d. Invalid S = L (16 cases: 10 equation-satisfying on small-order A + 6 on prime/mixed A).
    for idx in range(16):
        if idx < 10:
            tag, a_bytes, a_pt = small_a_encs[idx]
            r_bytes = pt_encode(ID_AFF)  # [L]B = ID_AFF!
            msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"es_l_{idx}")
            emit_edge("edge_s", f"edge_s:s_eq_l_eq_holds_{tag}", a_bytes, msg, r_bytes + L.to_bytes(32, "little"), want_override="invalid_sig")
        else:
            a_bytes = base_keys[idx % len(base_keys)][3] if idx < 13 else mixed_keys[idx % 7][4]
            msg = shake(f"es_l_p {idx}", 16)
            emit_edge("edge_s", f"edge_s:s_eq_l_general_{idx}", a_bytes, msg, id_bytes + L.to_bytes(32, "little"), want_override="invalid_sig")

    # 10e. Invalid S = L + 1 (16 cases: 10 equation-satisfying on small-order A + 6 on prime/mixed A).
    for idx in range(16):
        if idx < 10:
            tag, a_bytes, a_pt = small_a_encs[idx]
            r_bytes = pt_encode(B_AFF)  # [L + 1]B = B!
            msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, ID_AFF, True, f"es_lp1_{idx}")
            emit_edge("edge_s", f"edge_s:s_lp1_eq_holds_{tag}", a_bytes, msg, r_bytes + (L + 1).to_bytes(32, "little"), want_override="invalid_sig")
        else:
            a_bytes = base_keys[idx % len(base_keys)][3] if idx < 13 else mixed_keys[idx % 7][4]
            msg = shake(f"es_lp1_p {idx}", 16)
            emit_edge("edge_s", f"edge_s:s_lp1_general_{idx}", a_bytes, msg, pt_encode(B_AFF) + (L + 1).to_bytes(32, "little"), want_override="invalid_sig")

    # 10f. Invalid S = 2^255 - 1 (16 cases: 10 equation-satisfying on small-order A + 6 on prime/mixed A).
    r_max255 = pt_encode(aff_mul(max_255 % L, B_AFF))
    for idx in range(16):
        if idx < 10:
            tag, a_bytes, a_pt = small_a_encs[idx]
            msg, _k = find_msg_with_torsion_target(r_max255, a_bytes, a_pt, ID_AFF, True, f"es_m255_{idx}")
            emit_edge("edge_s", f"edge_s:s_max255_eq_holds_{tag}", a_bytes, msg, r_max255 + max_255.to_bytes(32, "little"), want_override="invalid_sig")
        else:
            a_bytes = base_keys[idx % len(base_keys)][3] if idx < 13 else mixed_keys[idx % 7][4]
            msg = shake(f"es_m255_p {idx}", 16)
            emit_edge("edge_s", f"edge_s:s_max255_general_{idx}", a_bytes, msg, r_max255 + max_255.to_bytes(32, "little"), want_override="invalid_sig")

    # 10g. Invalid S with bit 255 set: 2^255, 2^255 + 1, 2^256 - 1 (12 cases).
    hi_s_vals = [
        ("pow255", 1 << 255),
        ("pow255_p1", (1 << 255) + 1),
        ("max256", max_256),
        ("pow255_m_l", (1 << 255) + L),
    ]
    for idx in range(12):
        sname, sv = hi_s_vals[idx % 4]
        a_bytes = id_bytes if idx < 4 else (base_keys[idx % len(base_keys)][3] if idx < 8 else mixed_keys[idx % 7][4])
        r_bytes = pt_encode(aff_mul(sv % L, B_AFF))
        msg = shake(f"es_hi {idx}", 12)
        emit_edge("edge_s", f"edge_s:s_{sname}_{idx}", a_bytes, msg, r_bytes + sv.to_bytes(32, "little"), want_override="invalid_sig")

    # 10h. Malleable S = S_valid + m * L on real prime-order signatures (24 cases).
    for idx in range(24):
        _seed, pk, msg, sig = own_pure_samples[idx]
        r_bytes = sig[:32]
        s_val = int.from_bytes(sig[32:], "little")
        mult = 1 + (idx % 7)
        s_malleated = s_val + mult * L
        if s_malleated >= (1 << 256):
            mult = 1
            s_malleated = s_val + L
        assert s_malleated < (1 << 256)
        emit_edge("edge_s", f"edge_s:s_plus_{mult}l_{idx}", pk, msg, r_bytes + s_malleated.to_bytes(32, "little"), want_override="invalid_sig")

    # 11. Edge group: edge_cofactor (128 cases).
    # Systematic cofactor-vs-cofactorless matrix across torsion combinations.
    # 11a. 96 cofactor-valid, cofactorless-invalid signatures.
    for idx in range(96):
        kind = idx % 4
        if kind == 0:
            # Prime-order A, non-identity torsion U added to R = [r]B + U.
            _seed, s_val, _ap, a_bytes = base_keys[(idx // 4) % len(base_keys)]
            u_pt = torsion_pts[1 + ((idx // 4) % 7)]
            r_sc = (int.from_bytes(shake(f"cf0 {idx}", 64), "little") % (L - 2)) + 1
            r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
            msg = shake(f"cf0_m {idx}", 14)
            k = challenge_k(r_bytes, a_bytes, msg)
            sig_s = (r_sc + k * s_val) % L
            label = f"cofactor:prime_a_torsion_r_{idx}"
        elif kind == 1:
            # Mixed-order A = [s]B + T, R = [r]B + U with U != -[k]T.
            ti, s_val, t_pt, _am, a_bytes = mixed_keys[(idx // 4) % 7]
            u_pt = torsion_pts[(idx // 4) % 8]
            r_sc = (int.from_bytes(shake(f"cf1 {idx}", 64), "little") % (L - 2)) + 1
            r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
            msg, k = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, aff_neg(u_pt), False, f"cf1_{idx}")
            sig_s = (r_sc + k * s_val) % L
            label = f"cofactor:mixed_a_t{ti}_mismatch_{idx}"
        elif kind == 2:
            # Small-order A = T (non-identity), R = [r]B + U with U != -[k]T.
            tag, a_bytes, a_pt = non_id_small_a[(idx // 4) % len(non_id_small_a)]
            u_pt = torsion_pts[(idx // 4) % 8]
            r_sc = (int.from_bytes(shake(f"cf2 {idx}", 64), "little") % (L - 2)) + 1
            r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
            msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, aff_neg(u_pt), False, f"cf2_{idx}")
            sig_s = r_sc
            label = f"cofactor:small_a_{tag}_mismatch_{idx}"
        else:
            # Identity A, R = [r]B + U (non-identity U), S = r.
            u_pt = torsion_pts[1 + ((idx // 4) % 7)]
            r_sc = (int.from_bytes(shake(f"cf3 {idx}", 64), "little") % (L - 2)) + 1
            r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
            msg = shake(f"cf3_m {idx}", 14)
            sig_s = r_sc
            a_bytes = id_bytes
            label = f"cofactor:id_a_torsion_r_{idx}"
        sig = r_bytes + sig_s.to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, msg, sig)
        emit_edge("edge_cofactor", label, a_bytes, msg, sig, want_override="invalid_sig")

    # 11b. 32 cofactorless-valid signatures with non-trivial torsion cancellation U = -[k]T.
    for idx in range(32):
        if idx < 16:
            ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx % 7]
            # Pick a nonzero U in the subgroup generated by T.
            m_step = 1 if (idx % 2 == 0) else 3
            u_pt = aff_mul(m_step, aff_neg(t_pt))
            if u_pt == ID_AFF:
                u_pt = aff_neg(t_pt)
            r_sc = (int.from_bytes(shake(f"cfv0 {idx}", 64), "little") % (L - 2)) + 1
            r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
            msg, k = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, aff_neg(u_pt), True, f"cfv0_{idx}")
            sig_s = (r_sc + k * s_val) % L
            label = f"cofactor:mixed_a_t{ti}_cancel_valid_{idx}"
        else:
            tag, a_bytes, a_pt = non_id_small_a[(idx - 16) % len(non_id_small_a)]
            u_pt = aff_neg(a_pt)
            r_sc = (int.from_bytes(shake(f"cfv1 {idx}", 64), "little") % (L - 2)) + 1
            r_bytes = pt_encode(aff_add(aff_mul(r_sc, B_AFF), u_pt))
            msg, _k = find_msg_with_torsion_target(r_bytes, a_bytes, a_pt, aff_neg(u_pt), True, f"cfv1_{idx}")
            sig_s = r_sc
            label = f"cofactor:small_a_{tag}_cancel_valid_{idx}"
        sig = r_bytes + sig_s.to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, msg, sig)
        emit_edge("edge_cofactor", label, a_bytes, msg, sig, want_override="ok")

    # 12. Edge group: edge_domain_and_hash (64 cases).
    # Domain separation (pure vs ctx vs ph), context edge cases, swapped R/A hash order.
    # 12a. Cross-mode rejections (24 cases).
    for idx in range(6):
        seed = shake(f"dom_cross {idx}", 32)
        payload64 = hashlib.sha512(shake(f"dom_cross_m {idx}", 32)).digest()
        ctx = b"" if idx < 3 else shake(f"dom_cross_c {idx}", 16)
        pk_p, sig_p = ed_sign(seed, payload64, "pure", b"")
        _pk_c, sig_c = ed_sign(seed, payload64, "ctx", ctx)
        _pk_h, sig_h = ed_sign(seed, payload64, "ph", ctx)
        # Pure sig verified as ctx.
        emit_edge("edge_domain_and_hash", f"dom:pure_as_ctx_{idx}", pk_p, payload64, sig_p, mode="ctx", ctx=ctx, want_override="invalid_sig")
        # Ctx sig verified as pure.
        emit_edge("edge_domain_and_hash", f"dom:ctx_as_pure_{idx}", pk_p, payload64, sig_c, mode="pure", ctx=b"", want_override="invalid_sig")
        # Ctx sig verified as ph.
        emit_edge("edge_domain_and_hash", f"dom:ctx_as_ph_{idx}", pk_p, payload64, sig_c, mode="ph", ctx=ctx, want_override="invalid_sig")
        # Ph sig verified as ctx.
        emit_edge("edge_domain_and_hash", f"dom:ph_as_ctx_{idx}", pk_p, payload64, sig_h, mode="ctx", ctx=ctx, want_override="invalid_sig")

    # 12b. Small-order, mixed-order, non-canonical A and cofactor-only in ctx and ph modes (24 cases).
    for idx in range(12):
        mode = "ctx" if idx < 6 else "ph"
        ctx = shake(f"dom_edge_c {idx}", [0, 1, 128, 254, 255, 32][idx % 6])
        ti, s_val, t_pt, _am, a_bytes = mixed_keys[idx % 7]
        r_sc = (int.from_bytes(shake(f"dom_edge_r {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        # Valid mixed-order in ctx/ph.
        p_ok, k_ok = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, ID_AFF, True, f"de_ok_{idx}", mode, ctx)
        s_ok = (r_sc + k_ok * s_val) % L
        emit_edge("edge_domain_and_hash", f"dom:{mode}_mixed_valid_{idx}", a_bytes, p_ok, r_bytes + s_ok.to_bytes(32, "little"), mode=mode, ctx=ctx, want_override="ok")
        # Cofactor-only invalid in ctx/ph.
        p_cf, k_cf = find_msg_with_torsion_target(r_bytes, a_bytes, t_pt, ID_AFF, False, f"de_cf_{idx}", mode, ctx)
        s_cf = (r_sc + k_cf * s_val) % L
        sig_cf = r_bytes + s_cf.to_bytes(32, "little")
        assert verify_cofactor_eq(a_bytes, p_cf, sig_cf, mode, ctx)
        emit_edge("edge_domain_and_hash", f"dom:{mode}_mixed_cf_only_{idx}", a_bytes, p_cf, sig_cf, mode=mode, ctx=ctx, want_override="invalid_sig")

    # 12c. Signatures built with swapped hash order H(A || R || M) instead of H(R || A || M) (16 cases).
    for idx in range(16):
        mode = "pure" if idx < 8 else ("ctx" if idx < 12 else "ph")
        ctx = b"" if mode == "pure" else shake(f"swap_c {idx}", 16)
        seed, s_val, _ap, pk = base_keys[idx % len(base_keys)]
        payload = hashlib.sha512(shake(f"swap_m {idx}", 20)).digest() if mode == "ph" else shake(f"swap_m {idx}", 20)
        r_sc = (int.from_bytes(shake(f"swap_r {idx}", 64), "little") % (L - 2)) + 1
        r_bytes = pt_encode(aff_mul(r_sc, B_AFF))
        d2 = dom2(mode, ctx)
        # Deliberately hash A before R.
        k_swapped = int.from_bytes(hashlib.sha512(d2 + pk + r_bytes + payload).digest(), "little") % L
        s_swapped = (r_sc + k_swapped * s_val) % L
        emit_edge("edge_domain_and_hash", f"dom:swapped_ra_{mode}_{idx}", pk, payload, r_bytes + s_swapped.to_bytes(32, "little"), mode=mode, ctx=ctx, want_override="invalid_sig")

    assert edge_count >= 700, f"expected at least 700 edge cases, got {edge_count}"

    # 13. Bad public keys (24 cases: 6 wrong lengths + 18 not on curve).
    bad_pk_lens = [0, 1, 16, 31, 33, 64]
    dummy_sig = pt_encode(ID_AFF) + (0).to_bytes(32, "little")
    dummy_msg = b"bad_pk_test"
    for blen in bad_pk_lens:
        bad_pk = shake(f"bad_pk_len {blen}", blen)
        emit_edge("bad_public_keys", f"bad_pk:len_{blen}", bad_pk, dummy_msg, dummy_sig, want_override="bad_pk_len")
    # 7 non-canonical y >= p off-curve + 11 canonical y < p off-curve = 18 off-curve public keys.
    off_pks = []
    for k_off in range(19):
        if sqrt_y_to_x(k_off) is None:
            off_pks.append((f"gep{k_off}s{k_off & 1}", encode_raw(P + k_off, k_off & 1)))
    ctr = 0
    while len(off_pks) < 18:
        cand = shake(f"bad_pk_off {ctr}", 32)
        ctr += 1
        y_raw = int.from_bytes(cand, "little") & ((1 << 255) - 1)
        if y_raw < P and pt_decode_model(cand) is None:
            off_pks.append((f"off{ctr}", cand))
    for tag, bad_pk in off_pks:
        emit_edge("bad_public_keys", f"bad_pk:{tag}", bad_pk, dummy_msg, dummy_sig, want_override="bad_pk")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
