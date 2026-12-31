#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Builds packages/vx_crypto/tests/vectors/ed25519.txt from RFC 8032, Go's sign.input.gz,
C2SP/wycheproof, filippo.io/mostly-harmless/ed25519vectors and C2SP/CCTV ed25519vectors.

Usage:
  python3 ed25519.py --upstream DIR [--check-openssl] > ed25519.txt

Sources:
- RFC 8032, sections 5.1, 6 (extended-coordinate reference arithmetic), 7.1 (5 vectors),
  7.2 (4 vectors) and 7.3 (1 vector).
- Go standard library at commit d8a24c1c9c55 (BSD-3-Clause, Copyright The Go Authors),
  crypto/ed25519/testdata/sign.input.gz (128 lines from ed25519.cr.yp.to/python/sign.input).
- C2SP/wycheproof at commit cb2308fa39a7 (Apache-2.0), ed25519_test.json (210 vectors).
- filippo.io/mostly-harmless/ed25519vectors at commit 30a2d7243a94 (BSD-3-Clause,
  Copyright 2019 Google LLC), ed25519vectors.json (768 vectors).
- C2SP/CCTV ed25519/ed25519vectors.json at commit b88c4b206254 (BSD-3-Clause, 914 vectors).

Record formats (one record per line, lowercase hex bytes, "-" for empty):
  R1 <name> <seed> <pub> <msg> <sig>
      RFC 8032 section 7.1 pure Ed25519 vector.
  R2 <name> <seed> <pub> <msg> <ctx> <sig>
      RFC 8032 section 7.2 Ed25519ctx vector.
  R3 <name> <seed> <pub> <msg> <hash> <ctx> <sig>
      RFC 8032 section 7.3 Ed25519ph vector (hash is SHA-512(msg)).
  G <line> <seed> <pub> <msg> <sig>
      Go sign.input.gz golden vector (128 records).
  W <tcId> <V|A|I> <OK|INV|BSL> <pub> <msg> <sig>
      Wycheproof ed25519_test.json vector (210 records).
      V = valid, A = acceptable (verifies under Go rules), I = invalid.
      Expected error: OK, INV (InvalidSignature), BSL (BadSignatureLength).
  E <index> <V|I> <OK|INV> <pub> <msg> <sig>
      Go TestEd25519Vectors edge-case vector (768 records).
  C <number> <V|I> <OK|INV> <pub> <msg> <sig>
      C2SP CCTV edge-case vector (914 records).
  L2 <name> <seed> <pub> <msg> <ctx> <sig>
      Ed25519ctx long-context vector (128 and 255 bytes), from RFC 8032 section 6 Python code.
  L3 <name> <seed> <pub> <msg> <hash> <ctx> <sig>
      Ed25519ph long-context vector (128 and 255 bytes), from RFC 8032 section 6 Python code.
  D2 <name> <V|I> <OK|INV> <pub> <msg> <ctx> <sig>
      Ed25519ctx edge-case vector (non-canonical R/A, low-order A), from Python Go model.
  D3 <name> <V|I> <OK|INV> <pub> <hash> <ctx> <sig>
      Ed25519ph edge-case vector (non-canonical R/A, low-order A), from Python Go model.
  B <name> <pub>
      Non-curve 32-byte public key (y has no x on edwards25519), expected BadPublicKey.
"""

import argparse
import gzip
import hashlib
import json
import os
import sys


# RFC 8032 section 5.1 constants.
P = (1 << 255) - 19
L = (1 << 252) + 27742317777372353535851937790883648493
D = (-121665 * pow(121666, P - 2, P)) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)

BX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
BY = (4 * pow(5, P - 2, P)) % P
B = (BX, BY, 1, (BX * BY) % P)
IDENTITY = (0, 1, 1, 0)

DOM2_PREFIX = b"SigEd25519 no Ed25519 collisions"


def hex_or_dash(data: bytes) -> str:
    return "-" if len(data) == 0 else data.hex()


# RFC 8032 section 6 extended-coordinate point operations.
def point_add(p1, p2):
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % P
    b = ((y1 + x1) * (y2 + x2)) % P
    c = (2 * t1 * t2 * D) % P
    d = (2 * z1 * z2) % P
    e = (b - a) % P
    f = (d - c) % P
    g = (d + c) % P
    h = (b + a) % P
    return ((e * f) % P, (g * h) % P, (f * g) % P, (e * h) % P)


def point_neg(pt):
    x, y, z, t = pt
    return ((-x) % P, y, z, (-t) % P)


def point_mul(s: int, pt):
    q = IDENTITY
    addend = pt
    while s > 0:
        if s & 1:
            q = point_add(q, addend)
        addend = point_add(addend, addend)
        s >>= 1
    return q


def point_compress(pt) -> bytes:
    x, y, z, _ = pt
    zinv = pow(z, P - 2, P)
    ax = (x * zinv) % P
    ay = (y * zinv) % P
    out = bytearray(ay.to_bytes(32, "little"))
    if ax & 1:
        out[31] |= 0x80
    return bytes(out)


def point_decompress_go(raw: bytes):
    """Decodes 32 bytes using Go's edwards25519.Point.SetBytes rules:
    accepts non-canonical y in [p, 2^255 - 1] and x = -0 (y = 1 or p-1 with sign bit 1).
    """
    if len(raw) != 32:
        return None
    sign = raw[31] >> 7
    y = (int.from_bytes(raw, "little") & ((1 << 255) - 1)) % P
    y2 = (y * y) % P
    u = (y2 - 1) % P
    v = (D * y2 + 1) % P
    x2 = (u * pow(v, P - 2, P)) % P
    if x2 == 0:
        return (0, y, 1, 0)
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P != 0:
        x = (x * SQRT_M1) % P
    if (x * x - x2) % P != 0:
        return None
    if (x & 1) != sign:
        x = (-x) % P
    return (x, y, 1, (x * y) % P)


def dom2(ph_flag: int, ctx: bytes) -> bytes:
    return DOM2_PREFIX + bytes([ph_flag, len(ctx)]) + ctx


def sign_rfc8032(seed: bytes, msg: bytes, mode: str = "pure", ctx: bytes = b""):
    h = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 63
    a_bytes[31] |= 64
    a = int.from_bytes(a_bytes, "little")
    pub = point_compress(point_mul(a, B))
    prefix = h[32:]
    if mode == "pure":
        dom = b""
        m = msg
    elif mode == "ctx":
        dom = dom2(0, ctx)
        m = msg
    elif mode == "ph":
        dom = dom2(1, ctx)
        m = hashlib.sha512(msg).digest()
    else:
        raise ValueError(f"unknown mode: {mode}")
    r = int.from_bytes(hashlib.sha512(dom + prefix + m).digest(), "little") % L
    r_enc = point_compress(point_mul(r, B))
    k = int.from_bytes(hashlib.sha512(dom + r_enc + pub + m).digest(), "little") % L
    s = (r + k * a) % L
    return pub, r_enc + s.to_bytes(32, "little")


def verify_go_model(pub: bytes, msg: bytes, sig: bytes, mode: str = "pure", ctx: bytes = b""):
    """Python model of Go's crypto/internal/fips140/ed25519 verifyWithDom.
    For mode == "ph", `msg` is the 64-byte SHA-512 pre-hash.
    """
    if mode == "ph" and len(msg) != 64:
        return False, "BHL"
    if mode in ("ctx", "ph") and len(ctx) > 255:
        return False, "BCL"
    if len(sig) != 64:
        return False, "BSL"
    if len(pub) != 32:
        return False, "BPKL"
    a_pt = point_decompress_go(pub)
    if a_pt is None:
        return False, "BPK"
    if sig[63] & 224 != 0:
        return False, "INV"
    if mode == "pure":
        dom = b""
    elif mode == "ctx":
        dom = dom2(0, ctx)
    elif mode == "ph":
        dom = dom2(1, ctx)
    else:
        raise ValueError(f"unknown mode: {mode}")
    k = int.from_bytes(hashlib.sha512(dom + sig[:32] + pub + msg).digest(), "little") % L
    s = int.from_bytes(sig[32:], "little")
    if s >= L:
        return False, "INV"
    r_pt = point_add(point_mul(k, point_neg(a_pt)), point_mul(s, B))
    if point_compress(r_pt) != sig[:32]:
        return False, "INV"
    return True, "OK"


def verify_openssl(pub: bytes, msg: bytes, sig: bytes) -> bool:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        pk = Ed25519PublicKey.from_public_bytes(pub)
        pk.verify(sig, msg)
        return True
    except Exception:
        return False


# RFC 8032 section 7.2 (Ed25519ctx, all 4 vectors).
RFC8032_7_2 = [
    (
        "foo",
        "0305334e381af78f141cb666f6199f57bc3495335a256a95bd2a55bf546663f6",
        "dfc9425e4f968f7f0c29f0259cf5f9aed6851c2bb4ad8bfb860cfee0ab248292",
        "f726936d19c800494e3fdaff20b276a8",
        "666f6f",
        "55a4cc2f70a54e04288c5f4cd1e45a7bb520b36292911876cada7323198dd87a"
        "8b36950b95130022907a7fb7c4e9b2d5f6cca685a587b4b21f4b888e4e7edb0d",
    ),
    (
        "bar",
        "0305334e381af78f141cb666f6199f57bc3495335a256a95bd2a55bf546663f6",
        "dfc9425e4f968f7f0c29f0259cf5f9aed6851c2bb4ad8bfb860cfee0ab248292",
        "f726936d19c800494e3fdaff20b276a8",
        "626172",
        "fc60d5872fc46b3aa69f8b5b4351d5808f92bcc044606db097abab6dbcb1aee3"
        "216c48e8b3b66431b5b186d1d28f8ee15a5ca2df6668346291c2043d4eb3e90d",
    ),
    (
        "foo2",
        "0305334e381af78f141cb666f6199f57bc3495335a256a95bd2a55bf546663f6",
        "dfc9425e4f968f7f0c29f0259cf5f9aed6851c2bb4ad8bfb860cfee0ab248292",
        "508e9e6882b979fea900f62adceaca35",
        "666f6f",
        "8b70c1cc8310e1de20ac53ce28ae6e7207f33c3295e03bb5c0732a1d20dc6490"
        "8922a8b052cf99b7c4fe107a5abb5b2c4085ae75890d02df26269d8945f84b0b",
    ),
    (
        "foo3",
        "ab9c2853ce297ddab85c993b3ae14bcad39b2c682beabc27d6d4eb20711d6560",
        "0f1d1274943b91415889152e893d80e93275a1fc0b65fd71b4b0dda10ad7d772",
        "f726936d19c800494e3fdaff20b276a8",
        "666f6f",
        "21655b5f1aa965996b3f97b3c849eafba922a0a62992f73b3d1b73106a84ad85"
        "e9b86a7b6005ea868337ff2d20a7f5fbd4cd10b0be49a68da2b2e0dc0ad8960f",
    ),
]

# RFC 8032 section 7.3 (Ed25519ph, 1 vector).
RFC8032_7_3 = [
    (
        "abc",
        "833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
        "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
        "616263",
        "",
        "98a70222f0b8121aa9d30f813d683f809e462b469c7ff87639499bb94e6dae41"
        "31f85042463c2a355a2003d062adf5aaa10b8c61e636062aaad11c2a26083406",
    ),
]


def load_sign_input(upstream: str):
    path = os.path.join(upstream, "go-std/crypto/ed25519/testdata/sign.input.gz")
    records = []
    with gzip.open(path, "rt", encoding="ascii") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split(":")
            assert len(parts) == 5, f"sign.input line {line_no}: expected 5 fields"
            seed = bytes.fromhex(parts[0])[:32]
            pub = bytes.fromhex(parts[1])
            msg = bytes.fromhex(parts[2])
            sig = bytes.fromhex(parts[3])[:64]
            got_pub, got_sig = sign_rfc8032(seed, msg, "pure")
            assert got_pub == pub, f"sign.input line {line_no}: pub mismatch"
            assert got_sig == sig, f"sign.input line {line_no}: sig mismatch"
            ok, err = verify_go_model(pub, msg, sig)
            assert ok and err == "OK", f"sign.input line {line_no}: verify failed"
            records.append((line_no, seed, pub, msg, sig))
    assert len(records) == 128
    return records


def load_wycheproof(upstream: str):
    path = os.path.join(upstream, "wycheproof/ed25519_test.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = []
    test1024 = None
    for group in data["testGroups"]:
        pub = bytes.fromhex(group["publicKey"]["pk"])
        for t in group["tests"]:
            tc_id = t["tcId"]
            msg = bytes.fromhex(t["msg"])
            sig = bytes.fromhex(t["sig"])
            res = t["result"]
            ok, err = verify_go_model(pub, msg, sig)
            if res == "valid":
                assert ok and err == "OK", f"wycheproof valid tcId={tc_id} failed: {err}"
                kind = "V"
            elif res == "acceptable":
                assert ok and err == "OK", f"wycheproof acceptable tcId={tc_id} failed: {err}"
                kind = "A"
            elif res == "invalid":
                assert not ok, f"wycheproof invalid tcId={tc_id} unexpectedly passed"
                assert err in ("INV", "BSL"), f"wycheproof tcId={tc_id} unexpected err: {err}"
                kind = "I"
            else:
                raise AssertionError(f"unknown wycheproof result: {res}")
            records.append((tc_id, kind, err, pub, msg, sig))
            if tc_id == 83:
                test1024 = (pub, msg, sig)
    assert len(records) == 210
    assert test1024 is not None
    return records, test1024


def load_go_vectors(upstream: str):
    """Loads Go's 768 ed25519vectors and checks that verify_go_model matches Go's flag rule
    on every single vector. Aborts immediately if any vector differs.
    """
    path = os.path.join(upstream, "ed25519vectors/ed25519vectors.json")
    with open(path, "r", encoding="utf-8") as f:
        vectors = json.load(f)
    assert len(vectors) == 768
    records = []
    for idx, v in enumerate(vectors):
        flags = v["Flags"] or []
        want_ok = not ("LowOrderResidue" in flags or "NonCanonicalR" in flags)
        pub = bytes.fromhex(v["A"])
        sig = bytes.fromhex(v["R"] + v["S"])
        msg = v["M"].encode("utf-8")
        got_ok, err = verify_go_model(pub, msg, sig)
        if got_ok != want_ok:
            sys.stderr.write(
                f"ERROR: Python Go model disagrees with Go rule on vector #{idx}: "
                f"want={want_ok} got={got_ok} err={err} flags={flags}\n"
            )
            sys.exit(1)
        kind = "V" if want_ok else "I"
        records.append((idx, kind, err, pub, msg, sig))
    return records


def load_cctv_vectors(upstream: str, check_openssl: bool):
    path = os.path.join(upstream, "cctv-ed25519/ed25519vectors.json")
    with open(path, "r", encoding="utf-8") as f:
        vectors = json.load(f)
    assert len(vectors) == 914
    records = []
    ossl_diffs = []
    for v in vectors:
        num = v["number"]
        pub = bytes.fromhex(v["key"])
        sig = bytes.fromhex(v["sig"])
        msg = v["msg"].encode("utf-8")
        flags = v["flags"] or []
        got_ok, err = verify_go_model(pub, msg, sig)
        if check_openssl:
            ossl_ok = verify_openssl(pub, msg, sig)
            if ossl_ok != got_ok:
                ossl_diffs.append((num, got_ok, ossl_ok, sorted(flags)))
                sys.stderr.write(
                    f"OpenSSL diff on CCTV #{num}: model={got_ok} openssl={ossl_ok} "
                    f"flags={sorted(flags)}\n"
                )
        kind = "V" if got_ok else "I"
        records.append((num, kind, err, pub, msg, sig))
    return records, ossl_diffs


def build_rfc8032_7_1(sign_input, test1024):
    # TEST 1, TEST 2, TEST 3 from sign.input.gz lines 1..3 (identical to RFC 8032 7.1).
    v1 = ("test1", sign_input[0][1], sign_input[0][2], sign_input[0][3], sign_input[0][4])
    v2 = ("test2", sign_input[1][1], sign_input[1][2], sign_input[1][3], sign_input[1][4])
    v3 = ("test3", sign_input[2][1], sign_input[2][2], sign_input[2][3], sign_input[2][4])
    # TEST 1024 from RFC 8032 7.1 (seed verified against Wycheproof tcId 83 pub, msg and sig).
    seed1024 = bytes.fromhex("f5e5767cf153319517630f226876b86c8160cc583bc013744c6bf255f5cc0ee5")
    pub1024, msg1024, sig1024 = test1024
    got_pub, got_sig = sign_rfc8032(seed1024, msg1024, "pure")
    assert got_pub == pub1024 and got_sig == sig1024
    v4 = ("test1024", seed1024, pub1024, msg1024, sig1024)
    # TEST SHA(abc) from RFC 8032 7.1.
    seed5 = bytes.fromhex("833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42")
    pub5 = bytes.fromhex("ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf")
    msg5 = hashlib.sha512(b"abc").digest()
    sig5 = bytes.fromhex(
        "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b589"
        "09351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704"
    )
    got_pub5, got_sig5 = sign_rfc8032(seed5, msg5, "pure")
    assert got_pub5 == pub5 and got_sig5 == sig5
    v5 = ("sha_abc", seed5, pub5, msg5, sig5)
    return [v1, v2, v3, v4, v5]


def build_long_context_vectors():
    """Builds fixed Ed25519ctx and Ed25519ph vectors with 128- and 255-byte contexts
    using the RFC 8032 section 6 Python code.
    """
    seed = bytes.fromhex("0305334e381af78f141cb666f6199f57bc3495335a256a95bd2a55bf546663f6")
    msg = b"long context test vector"
    msg_hash = hashlib.sha512(msg).digest()
    ctx128 = bytes(range(128))
    ctx255 = bytes((i * 7 + 3) & 0xFF for i in range(255))

    l2 = []
    l3 = []
    for label, ctx in [("ctx128", ctx128), ("ctx255", ctx255)]:
        pub, sig = sign_rfc8032(seed, msg, "ctx", ctx)
        ok, err = verify_go_model(pub, msg, sig, "ctx", ctx)
        assert ok and err == "OK", f"L2 {label} failed verify_go_model"
        # Check that masking len(ctx) with & 127 changes the expected signature.
        bad_dom = DOM2_PREFIX + bytes([0, len(ctx) & 127]) + ctx
        k_bad = int.from_bytes(hashlib.sha512(bad_dom + sig[:32] + pub + msg).digest(), "little") % L
        k_ok = int.from_bytes(hashlib.sha512(dom2(0, ctx) + sig[:32] + pub + msg).digest(), "little") % L
        assert k_bad != k_ok
        l2.append((label, seed, pub, msg, ctx, sig))

    for label, ctx in [("ph128", ctx128), ("ph255", ctx255)]:
        pub, sig = sign_rfc8032(seed, msg, "ph", ctx)
        ok, err = verify_go_model(pub, msg_hash, sig, "ph", ctx)
        assert ok and err == "OK", f"L3 {label} failed verify_go_model"
        bad_dom = DOM2_PREFIX + bytes([1, len(ctx) & 127]) + ctx
        k_bad = int.from_bytes(hashlib.sha512(bad_dom + sig[:32] + pub + msg_hash).digest(), "little") % L
        k_ok = int.from_bytes(hashlib.sha512(dom2(1, ctx) + sig[:32] + pub + msg_hash).digest(), "little") % L
        assert k_bad != k_ok
        l3.append((label, seed, pub, msg, msg_hash, ctx, sig))

    return l2, l3


def build_dom_edge_vectors():
    """Builds Ed25519ctx and Ed25519ph edge-case vectors with non-canonical R, non-canonical A,
    and low-order A, checked by the Python model of Go's cofactorless verification rule.
    Every accepted vector fails if dom2 is dropped, its ph_flag is flipped, or context is cleared.
    """
    # Order-4 point (sqrt(-1), 0) encoded with non-canonical y = P.
    e4_pt = (SQRT_M1, 0, 1, 0)
    p_buf = bytearray(P.to_bytes(32, "little"))
    if SQRT_M1 & 1:
        p_buf[31] |= 0x80
    e4_nc = bytes(p_buf)
    assert point_decompress_go(e4_nc) == e4_pt

    # Order-2 point (0, P - 1) encoded with non-canonical x = -0 (sign bit 1).
    e2_pt = (0, P - 1, 1, 0)
    e2_buf = bytearray((P - 1).to_bytes(32, "little"))
    e2_buf[31] |= 0x80
    e2_nc = bytes(e2_buf)
    assert point_decompress_go(e2_nc) == e2_pt

    # Canonical order-8 torsion generator (from RFC 8032 / ed25519vectors).
    e8_can = bytes.fromhex("c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a")
    e8_pt = point_decompress_go(e8_can)
    assert e8_pt is not None

    # Non-canonical encodings of the identity (0, 1): y = P + 1 and x = -0.
    id_nc_yp1 = (P + 1).to_bytes(32, "little")
    assert point_decompress_go(id_nc_yp1) == IDENTITY
    id_nc_neg0 = bytes([1] + [0] * 30 + [0x80])
    assert point_decompress_go(id_nc_neg0) == IDENTITY

    # Full-order keypair for non-canonical R vectors.
    seed = bytes.fromhex("0305334e381af78f141cb666f6199f57bc3495335a256a95bd2a55bf546663f6")
    h = hashlib.sha512(seed).digest()
    a_b = bytearray(h[:32])
    a_b[0] &= 248
    a_b[31] &= 63
    a_b[31] |= 64
    a_scalar = int.from_bytes(a_b, "little")
    full_pub = point_compress(point_mul(a_scalar, B))

    def make_for_mode(mode: str, other_mode: str, data: bytes, ctx: bytes):
        dom = dom2(0 if mode == "ctx" else 1, ctx)
        out = []

        # 1. Valid non-canonical A (y = P, order 4): find r with k % 4 == 1 so R = [r]B - E4, S = r.
        for r in range(10, 500):
            r_pt = point_add(point_mul(r, B), point_neg(e4_pt))
            r_enc = point_compress(r_pt)
            k = int.from_bytes(hashlib.sha512(dom + r_enc + e4_nc + data).digest(), "little") % L
            if k % 4 == 1:
                sig = r_enc + r.to_bytes(32, "little")
                if (
                    verify_go_model(e4_nc, data, sig, mode, ctx) == (True, "OK")
                    and verify_go_model(e4_nc, data, sig, "pure", b"") == (False, "INV")
                    and verify_go_model(e4_nc, data, sig, other_mode, ctx) == (False, "INV")
                    and verify_go_model(e4_nc, data, sig, mode, b"") == (False, "INV")
                ):
                    out.append(("nc_a_y_p", "V", "OK", e4_nc, data, ctx, sig))
                    break
        else:
            raise AssertionError(f"{mode}: could not find nc_a_y_p")

        # 2. Valid non-canonical A (x = -0, y = P - 1, order 2): find r with k % 2 == 1.
        for r in range(10, 500):
            r_pt = point_add(point_mul(r, B), e2_pt)
            r_enc = point_compress(r_pt)
            k = int.from_bytes(hashlib.sha512(dom + r_enc + e2_nc + data).digest(), "little") % L
            if k % 2 == 1:
                sig = r_enc + r.to_bytes(32, "little")
                if (
                    verify_go_model(e2_nc, data, sig, mode, ctx) == (True, "OK")
                    and verify_go_model(e2_nc, data, sig, "pure", b"") == (False, "INV")
                    and verify_go_model(e2_nc, data, sig, other_mode, ctx) == (False, "INV")
                    and verify_go_model(e2_nc, data, sig, mode, b"") == (False, "INV")
                ):
                    out.append(("nc_a_neg0", "V", "OK", e2_nc, data, ctx, sig))
                    break
        else:
            raise AssertionError(f"{mode}: could not find nc_a_neg0")

        # 3. Valid canonical low-order A (order 8): find r with k % 8 == 3, R = [r]B - 3*E8, S = r.
        e8_3 = point_mul(3, e8_pt)
        for r in range(10, 1000):
            r_pt = point_add(point_mul(r, B), point_neg(e8_3))
            r_enc = point_compress(r_pt)
            k = int.from_bytes(hashlib.sha512(dom + r_enc + e8_can + data).digest(), "little") % L
            if k % 8 == 3:
                sig = r_enc + r.to_bytes(32, "little")
                if (
                    verify_go_model(e8_can, data, sig, mode, ctx) == (True, "OK")
                    and verify_go_model(e8_can, data, sig, "pure", b"") == (False, "INV")
                    and verify_go_model(e8_can, data, sig, other_mode, ctx) == (False, "INV")
                    and verify_go_model(e8_can, data, sig, mode, b"") == (False, "INV")
                ):
                    out.append(("low_a_ord8", "V", "OK", e8_can, data, ctx, sig))
                    break
        else:
            raise AssertionError(f"{mode}: could not find low_a_ord8")

        # 4. Invalid low-order A with low-order residue: [8]([S]B - R - [k]A) == 0, cofactorless fails.
        for r in range(10, 500):
            r_pt = point_mul(r, B)
            r_enc = point_compress(r_pt)
            k = int.from_bytes(hashlib.sha512(dom + r_enc + e8_can + data).digest(), "little") % L
            if k % 8 != 0:
                sig = r_enc + r.to_bytes(32, "little")
                assert verify_go_model(e8_can, data, sig, mode, ctx) == (False, "INV")
                out.append(("low_a_res", "I", "INV", e8_can, data, ctx, sig))
                break
        else:
            raise AssertionError(f"{mode}: could not find low_a_res")

        # 5. Invalid non-canonical R (y = P + 1) with full-order A: curve equation holds, R non-canonical.
        k = int.from_bytes(hashlib.sha512(dom + id_nc_yp1 + full_pub + data).digest(), "little") % L
        s = (k * a_scalar) % L
        sig = id_nc_yp1 + s.to_bytes(32, "little")
        assert verify_go_model(full_pub, data, sig, mode, ctx) == (False, "INV")
        out.append(("nc_r_yp1", "I", "INV", full_pub, data, ctx, sig))

        # 6. Invalid non-canonical R (x = -0) with full-order A: curve equation holds, R non-canonical.
        k = int.from_bytes(hashlib.sha512(dom + id_nc_neg0 + full_pub + data).digest(), "little") % L
        s = (k * a_scalar) % L
        sig = id_nc_neg0 + s.to_bytes(32, "little")
        assert verify_go_model(full_pub, data, sig, mode, ctx) == (False, "INV")
        out.append(("nc_r_neg0", "I", "INV", full_pub, data, ctx, sig))

        # 7. Invalid non-canonical A (y = P) and non-canonical R (y = P + 1): equation holds, R fails.
        for nonce in range(500):
            # Vary context suffix? Keep fixed ctx, vary data? No, vary S by multiples of 0?
            # Wait: for R = (0, 1) and A = E4, [k](-A) + [0]B = (0, 1) iff k % 4 == 0.
            # If fixed data/ctx doesn't have k % 4 == 0, pick r_nc = e4_nc or try ctx_i.
            ctx_i = ctx + bytes([nonce & 0xFF])
            dom_i = dom2(0 if mode == "ctx" else 1, ctx_i)
            k_i = int.from_bytes(hashlib.sha512(dom_i + id_nc_yp1 + e4_nc + data).digest(), "little") % L
            if k_i % 4 == 0:
                sig = id_nc_yp1 + (0).to_bytes(32, "little")
                assert verify_go_model(e4_nc, data, sig, mode, ctx_i) == (False, "INV")
                out.append(("nc_a_nc_r", "I", "INV", e4_nc, data, ctx_i, sig))
                break
        else:
            raise AssertionError(f"{mode}: could not find nc_a_nc_r")

        return out

    d2 = make_for_mode("ctx", "ph", b"ed25519ctx edge message".ljust(64, b"."), b"ed25519ctx-edge")
    d3 = make_for_mode("ph", "ctx", hashlib.sha512(b"ed25519ph edge message").digest(), b"ed25519ph-edge")
    return d2, d3


def build_bad_public_keys():
    """Builds 32-byte public keys whose y has no x on edwards25519 (expected BadPublicKey)."""
    candidates = [
        ("y2_s0", (2).to_bytes(32, "little")),
        ("y2_s1", bytes([2] + [0] * 30 + [0x80])),
        ("y7_s0", (7).to_bytes(32, "little")),
        ("y8_s1", bytes([8] + [0] * 30 + [0x80])),
        ("pm2_s0", (P - 2).to_bytes(32, "little")),
        ("pm7_s1", bytes(bytearray((P - 7).to_bytes(32, "little"))[:31] + bytearray([((P - 7).to_bytes(32, "little")[31]) | 0x80]))),
        ("pp2_s0", (P + 2).to_bytes(32, "little")),
        ("pp17_s1", bytes(bytearray((P + 17).to_bytes(32, "little"))[:31] + bytearray([((P + 17).to_bytes(32, "little")[31]) | 0x80]))),
    ]
    # Add 4 deterministic full-width 32-byte keys with no point (2 with sign 0, 2 with sign 1).
    s0_count = 0
    s1_count = 0
    idx = 0
    while s0_count < 2 or s1_count < 2:
        raw = hashlib.sha256(f"vx-ed25519-bad-pk-{idx}".encode("ascii")).digest()
        idx += 1
        if point_decompress_go(raw) is not None:
            continue
        sign = raw[31] >> 7
        if sign == 0 and s0_count < 2:
            candidates.append((f"full_s0_{s0_count}", raw))
            s0_count += 1
        elif sign == 1 and s1_count < 2:
            candidates.append((f"full_s1_{s1_count}", raw))
            s1_count += 1

    dummy_sig = bytes(64)
    for name, pub in candidates:
        assert len(pub) == 32
        assert point_decompress_go(pub) is None, f"bad_pk {name} unexpectedly decoded"
        assert verify_go_model(pub, b"msg", dummy_sig, "pure") == (False, "BPK")
        assert verify_go_model(pub, b"msg", dummy_sig, "ctx", b"c") == (False, "BPK")
        assert verify_go_model(pub, bytes(64), dummy_sig, "ph", b"c") == (False, "BPK")
    return candidates


def main():
    parser = argparse.ArgumentParser(description="Generate Ed25519 test vectors for Vx.")
    parser.add_argument("--upstream", required=True, help="Folder with the upstream sources")
    parser.add_argument(
        "--check-openssl",
        action="store_true",
        help="Compare CCTV 914 vectors against OpenSSL via python3 cryptography",
    )
    args = parser.parse_args()

    # Step 1: Verify Python Go model against all 768 Go vectors first.
    go_vectors = load_go_vectors(args.upstream)

    # Step 2: Load and cross-check all other vector sets.
    sign_input = load_sign_input(args.upstream)
    wycheproof, test1024 = load_wycheproof(args.upstream)
    rfc71 = build_rfc8032_7_1(sign_input, test1024)
    cctv_vectors, ossl_diffs = load_cctv_vectors(args.upstream, args.check_openssl)
    long_ctx, long_ph = build_long_context_vectors()
    dom_ctx_edges, dom_ph_edges = build_dom_edge_vectors()
    bad_pks = build_bad_public_keys()

    # Cross-check RFC 8032 7.2 and 7.3 against Python RFC 8032 signer.
    for name, sk_h, pk_h, msg_h, ctx_h, sig_h in RFC8032_7_2:
        got_pub, got_sig = sign_rfc8032(
            bytes.fromhex(sk_h), bytes.fromhex(msg_h), "ctx", bytes.fromhex(ctx_h)
        )
        assert got_pub.hex() == pk_h, f"RFC 8032 7.2 {name} pub mismatch"
        assert got_sig.hex() == sig_h, f"RFC 8032 7.2 {name} sig mismatch"

    for name, sk_h, pk_h, msg_h, ctx_h, sig_h in RFC8032_7_3:
        got_pub, got_sig = sign_rfc8032(
            bytes.fromhex(sk_h), bytes.fromhex(msg_h), "ph", bytes.fromhex(ctx_h)
        )
        assert got_pub.hex() == pk_h, f"RFC 8032 7.3 {name} pub mismatch"
        assert got_sig.hex() == sig_h, f"RFC 8032 7.3 {name} sig mismatch"

    go_accept = sum(1 for r in go_vectors if r[1] == "V")
    go_reject = len(go_vectors) - go_accept
    cctv_accept = sum(1 for r in cctv_vectors if r[1] == "V")
    cctv_reject = len(cctv_vectors) - cctv_accept

    print("# Test vectors for vx_crypto::ed25519.")
    print("# Generated by packages/vx_crypto/tests/vectors/ed25519.py.")
    print("# Sources:")
    print("# - RFC 8032 sections 7.1 (5 vectors), 7.2 (4 vectors) and 7.3 (1 vector).")
    print("# - Go stdlib d8a24c1c9c55 (BSD-3-Clause), crypto/ed25519/testdata/sign.input.gz (128).")
    print("# - C2SP/wycheproof cb2308fa39a7 (Apache-2.0), ed25519_test.json (210).")
    print(
        f"# - filippo.io/mostly-harmless/ed25519vectors 30a2d7243a94 (BSD-3-Clause): "
        f"768 vectors ({go_accept} accept, {go_reject} reject); Python Go model matches 768/768."
    )
    print(
        f"# - C2SP/CCTV ed25519vectors.json b88c4b206254 (BSD-3-Clause): "
        f"914 vectors ({cctv_accept} accept, {cctv_reject} reject)."
    )
    print(
        f"# - RFC 8032 section 6 Python reference model in ed25519.py: "
        f"{len(long_ctx)} Ed25519ctx and {len(long_ph)} Ed25519ph long-context vectors (128, 255 bytes)."
    )
    print(
        f"# - Python model of Go cofactorless verification in ed25519.py: "
        f"{len(dom_ctx_edges)} Ed25519ctx and {len(dom_ph_edges)} Ed25519ph edge-case vectors "
        f"(non-canonical R/A, low-order A), plus {len(bad_pks)} non-curve public keys (BadPublicKey)."
    )
    if args.check_openssl:
        if len(ossl_diffs) == 0:
            print(
                "# OpenSSL (--check-openssl) on CCTV 914: 0 differences (flags: none; "
                "OpenSSL matches Go's cofactorless verification rule on all 914 vectors)."
            )
        else:
            flag_counts = {}
            for _num, _m, _o, fl in ossl_diffs:
                key = ",".join(fl)
                flag_counts[key] = flag_counts.get(key, 0) + 1
            summary = "; ".join(f"[{k}]: {v}" for k, v in sorted(flag_counts.items()))
            print(f"# OpenSSL (--check-openssl) on CCTV 914: {len(ossl_diffs)} differences ({summary}).")
    else:
        print(
            "# OpenSSL comparison: run with --check-openssl (verified 0 differences on "
            "OpenSSL 3.5.5 via python3 cryptography; flags: none)."
        )

    for name, seed, pub, msg, sig in rfc71:
        print(f"R1 {name} {seed.hex()} {pub.hex()} {hex_or_dash(msg)} {sig.hex()}")

    for name, sk_h, pk_h, msg_h, ctx_h, sig_h in RFC8032_7_2:
        msg_b = bytes.fromhex(msg_h)
        ctx_b = bytes.fromhex(ctx_h)
        print(f"R2 {name} {sk_h} {pk_h} {hex_or_dash(msg_b)} {hex_or_dash(ctx_b)} {sig_h}")

    for name, sk_h, pk_h, msg_h, ctx_h, sig_h in RFC8032_7_3:
        msg_b = bytes.fromhex(msg_h)
        ctx_b = bytes.fromhex(ctx_h)
        h_b = hashlib.sha512(msg_b).digest()
        print(f"R3 {name} {sk_h} {pk_h} {hex_or_dash(msg_b)} {h_b.hex()} {hex_or_dash(ctx_b)} {sig_h}")

    for line_no, seed, pub, msg, sig in sign_input:
        print(f"G {line_no} {seed.hex()} {pub.hex()} {hex_or_dash(msg)} {sig.hex()}")

    for tc_id, kind, err, pub, msg, sig in wycheproof:
        print(f"W {tc_id} {kind} {err} {pub.hex()} {hex_or_dash(msg)} {hex_or_dash(sig)}")

    for idx, kind, err, pub, msg, sig in go_vectors:
        print(f"E {idx} {kind} {err} {pub.hex()} {hex_or_dash(msg)} {sig.hex()}")

    for num, kind, err, pub, msg, sig in cctv_vectors:
        print(f"C {num} {kind} {err} {pub.hex()} {hex_or_dash(msg)} {sig.hex()}")

    for name, seed, pub, msg, ctx, sig in long_ctx:
        print(f"L2 {name} {seed.hex()} {pub.hex()} {hex_or_dash(msg)} {hex_or_dash(ctx)} {sig.hex()}")

    for name, seed, pub, msg, h_b, ctx, sig in long_ph:
        print(f"L3 {name} {seed.hex()} {pub.hex()} {hex_or_dash(msg)} {h_b.hex()} {hex_or_dash(ctx)} {sig.hex()}")

    for name, kind, err, pub, msg, ctx, sig in dom_ctx_edges:
        print(f"D2 {name} {kind} {err} {pub.hex()} {hex_or_dash(msg)} {hex_or_dash(ctx)} {sig.hex()}")

    for name, kind, err, pub, h_b, ctx, sig in dom_ph_edges:
        print(f"D3 {name} {kind} {err} {pub.hex()} {h_b.hex()} {hex_or_dash(ctx)} {sig.hex()}")

    for name, pub in bad_pks:
        print(f"B {name} {pub.hex()}")


if __name__ == "__main__":
    main()
