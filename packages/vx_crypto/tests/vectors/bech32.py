#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes the test vectors for Bech32 (BIP-173) and Bech32m (BIP-350) as the text records
that tests/frontend/pass/packages/vx_crypto_bech32.vx reads.

Usage:
  bech32.py > bech32.txt

Sources:
- BIP-173 ("Base32 address format for native v0-16 witness outputs"), Authors: Pieter Wuille and
  Greg Maxwell, License: BSD-2-Clause, bitcoin/bips at commit
  242abfcffd4c15bba17513ef707931063954bebb.
- BIP-350 ("Bech32m format for v1+ witness addresses"), Author: Pieter Wuille, License:
  BSD-2-Clause, bitcoin/bips at commit 242abfcffd4c15bba17513ef707931063954bebb.

Mapping of BIP-173 and BIP-350 invalid vector prose reasons to Bech32Error variants:
- "HRP character out of range" -> BadHrpChar(0)
  Note on non-ASCII bytes: Vx `String` holds valid UTF-8, so 0x80 and 0xFF are encoded in UTF-8
  as U+0080 (0xC2 0x80) and U+00FF (0xC3 0xBF) for `bech32_decode` (index 0 and index 8 still
  hold bytes > 126), while the raw single-byte forms (0x80 and 0xFF) are also included for
  `bech32_decode_secret` (which takes `&Slice<Secret<u8>>`).
- "overall max length exceeded" -> TooLong (length 91 > BECH32_MAX_LEN = 90)
- "No separator character" -> NoSeparator
- "Empty HRP" / "empty HRP" -> EmptyHrp
- "Invalid data character" -> BadChar(index)
- "Too short checksum" -> TooShort (fewer than 6 characters after the last '1')
- "Invalid character in checksum" -> BadChar(index)
- "checksum calculated with uppercase form of HRP" -> BadChecksum
- "zero padding of more than 4 bits" -> BadPadding (from `bech32_words_to_bytes`)
- "Non-zero padding in 8-to-5 conversion" -> BadPadding (from `bech32_words_to_bytes`)

Record formats (one line per record, bytes are lowercase hex, "-" is empty):
  V <source> <number> <variant> <max_len> <text_hex> <hrp_hex> <words_hex> <bytes_ok> <bytes_hex>
  I <source> <number> <max_len> <text_hex> <err_name> <err_idx> <secret_hrp_hex> <raw_hex>
  P <source> <number> <variant> <text_hex> <hrp_hex>
  G <number> <variant> <hrp_hex> <data_hex> <encoded_hex>
"""

import hashlib
import sys

BIP_COMMIT = "242abfcffd4c15bba17513ef707931063954bebb"

HEADER = f"""# Test vectors for Bech32 (BIP-173) and Bech32m (BIP-350).
# packages/vx_crypto/tests/vectors/bech32.py made this file.
# Sources:
#   BIP-173: Pieter Wuille and Greg Maxwell, bitcoin/bips commit {BIP_COMMIT} (BSD-2-Clause).
#   BIP-350: Pieter Wuille, bitcoin/bips commit {BIP_COMMIT} (BSD-2-Clause).
# Source B: BIP-173 valid checksums (7), invalid checksums (12), and invalid padding (2).
# Source M: BIP-350 valid checksums (7), invalid checksums (14), and invalid padding (2).
# Source G: generated vectors for HRPs "age" and "AGE-SECRET-KEY-", both variants, lengths
#   0..=40 and 1216 bytes (data from SHAKE-256 of a label).
# Formats (bytes in lowercase hex, "-" is empty):
#   V <src> <num> <var> <max_len> <text> <hrp> <words> <bytes_ok> <bytes>
#   I <src> <num> <max_len> <text> <err> <err_idx> <secret_hrp> <raw_text>
#   P <src> <num> <var> <text> <hrp>
#   G <num> <var> <hrp> <data> <encoded>"""

CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
GEN = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
BECH32_CONST = 1
BECH32M_CONST = 0x2BC830A3
BECH32_MAX_LEN = 90


def polymod(values):
    chk = 1
    for v in values:
        b = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            chk ^= GEN[i] if ((b >> i) & 1) else 0
    return chk


def hrp_expand(hrp):
    return [ord(x) >> 5 for x in hrp] + [0] + [ord(x) & 31 for x in hrp]


def create_checksum(hrp_lower, words, variant):
    const = BECH32_CONST if variant == "b" else BECH32M_CONST
    pm = polymod(hrp_expand(hrp_lower) + words + [0, 0, 0, 0, 0, 0]) ^ const
    return [(pm >> (5 * (5 - i))) & 31 for i in range(6)]


def bech32_encode(variant, hrp, words):
    if not hrp:
        raise ValueError("EmptyHrp")
    has_upper = any("A" <= c <= "Z" for c in hrp)
    has_lower = any("a" <= c <= "z" for c in hrp)
    if has_upper and has_lower:
        raise ValueError("MixedCase")
    for c in hrp:
        if ord(c) < 33 or ord(c) > 126:
            raise ValueError("BadHrpChar")
    for w in words:
        if w < 0 or w >= 32:
            raise ValueError("BadWord")
    hrp_lower = hrp.lower()
    combined = words + create_checksum(hrp_lower, words, variant)
    body = "".join(CHARSET[d] for d in combined)
    if has_upper:
        body = body.upper()
    return hrp + "1" + body


def bech32_decode_utf8(text_bytes, max_len):
    """Decodes UTF-8 encoded bytes using the exact check order of `vx_crypto::bech32`."""
    n = len(text_bytes)
    if n > max_len:
        return ("TooLong", -1, None, None, None)
    has_upper = any(65 <= b <= 90 for b in text_bytes)
    has_lower = any(97 <= b <= 122 for b in text_bytes)
    if has_upper and has_lower:
        return ("MixedCase", -1, None, None, None)
    sep = text_bytes.rfind(ord("1"))
    if sep < 0:
        return ("NoSeparator", -1, None, None, None)
    if sep == 0:
        return ("EmptyHrp", -1, None, None, None)
    for i in range(sep):
        b = text_bytes[i]
        if b < 33 or b > 126:
            return ("BadHrpChar", i, None, None, None)
    hrp_lower = text_bytes[:sep].decode("ascii").lower()
    data_start = sep + 1
    if n - data_start < 6:
        return ("TooShort", -1, None, None, None)
    all_words = []
    for i in range(data_start, n):
        b = text_bytes[i]
        if 65 <= b <= 90:
            b += 32
        if b >= 128:
            return ("BadChar", i, None, None, None)
        idx = CHARSET.find(chr(b))
        if idx < 0:
            return ("BadChar", i, None, None, None)
        all_words.append(idx)
    chk = polymod(hrp_expand(hrp_lower) + all_words)
    if chk == BECH32_CONST:
        variant = "b"
    elif chk == BECH32M_CONST:
        variant = "m"
    else:
        return ("BadChecksum", -1, None, None, None)
    return (None, -1, hrp_lower, all_words[:-6], variant)


def bytes_to_words(data):
    acc = 0
    bits = 0
    out = []
    for b in data:
        acc = ((acc << 8) | b) & 0xFFF
        bits += 8
        while bits >= 5:
            bits -= 5
            out.append((acc >> bits) & 31)
    if bits > 0:
        out.append((acc << (5 - bits)) & 31)
    return out


def words_to_bytes(words):
    acc = 0
    bits = 0
    out = []
    for i, w in enumerate(words):
        if w < 0 or w >= 32:
            return (None, ("BadWord", i))
        acc = ((acc << 5) | w) & 0xFFF
        bits += 5
        if bits >= 8:
            bits -= 8
            out.append((acc >> bits) & 255)
    if bits >= 5:
        return (None, ("BadPadding", -1))
    if bits > 0 and (acc & ((1 << bits) - 1)) != 0:
        return (None, ("BadPadding", -1))
    return (bytes(out), None)


def to_hex(data):
    if not data:
        return "-"
    return bytes(data).hex()


# BIP-173 valid Bech32 vectors (7).
BIP173_VALID = [
    "A12UEL5L",
    "a12uel5l",
    "an83characterlonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1tt5tgs",
    "abcdef1qpzry9x8gf2tvdw0s3jn54khce6mua7lmqqqxw",
    "11qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqc8247j",
    "split1checkupstagehandshakeupstreamerranterredcaperred2y9e3w",
    "?1ezyfcl",
]

# BIP-173 invalid Bech32 vectors (12):
# (utf8_bytes, raw_bytes, expected_err, expected_idx, secret_hrp)
BIP173_INVALID = [
    ("\x201nwldj5".encode("utf-8"), b"\x201nwldj5", "BadHrpChar", 0, "a"),
    ("\x7f1axkwrx".encode("utf-8"), b"\x7f1axkwrx", "BadHrpChar", 0, "a"),
    ("\x801eym55h".encode("utf-8"), b"\x801eym55h", "BadHrpChar", 0, "a"),
    (
        b"an84characterslonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1569pvx",
        b"an84characterslonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio1569pvx",
        "TooLong",
        -1,
        "an84characterslonghumanreadablepartthatcontainsthenumber1andtheexcludedcharactersbio",
    ),
    (b"pzry9x0s0muk", b"pzry9x0s0muk", "NoSeparator", -1, "a"),
    (b"1pzry9x0s0muk", b"1pzry9x0s0muk", "EmptyHrp", -1, "a"),
    (b"x1b4n0q5v", b"x1b4n0q5v", "BadChar", 2, "x"),
    (b"li1dgmt3", b"li1dgmt3", "TooShort", -1, "li"),
    ("de1lg7wt\xff".encode("utf-8"), b"de1lg7wt\xff", "BadChar", 8, "de"),
    (b"A1G7SGD8", b"A1G7SGD8", "BadChecksum", -1, "A"),
    (b"10a06t8", b"10a06t8", "EmptyHrp", -1, "a"),
    (b"1qzzfhee", b"1qzzfhee", "EmptyHrp", -1, "a"),
]

# BIP-173 invalid padding segwit vectors (2).
BIP173_INVALID_PADDING = [
    ("bc1zw508d6qejxtdg4y5r3zarvaryvqyzf3du", "bc", "b"),
    ("tb1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3pjxtptv", "tb", "b"),
]

# BIP-350 valid Bech32m vectors (7).
BIP350_VALID = [
    "A1LQFN3A",
    "a1lqfn3a",
    "an83characterlonghumanreadablepartthatcontainsthetheexcludedcharactersbioandnumber11sg7hg6",
    "abcdef1l7aum6echk45nj3s0wdvt2fg8x9yrzpqzd3ryx",
    "11llllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllllludsr8",
    "split1checkupstagehandshakeupstreamerranterredcaperredlc445v",
    "?1v759aa",
]

# BIP-350 invalid Bech32m vectors (14):
# (utf8_bytes, raw_bytes, expected_err, expected_idx, secret_hrp)
BIP350_INVALID = [
    ("\x201xj0phk".encode("utf-8"), b"\x201xj0phk", "BadHrpChar", 0, "a"),
    ("\x7f1g6xzxy".encode("utf-8"), b"\x7f1g6xzxy", "BadHrpChar", 0, "a"),
    ("\x801vctc34".encode("utf-8"), b"\x801vctc34", "BadHrpChar", 0, "a"),
    (
        b"an84characterslonghumanreadablepartthatcontainsthetheexcludedcharactersbioandnumber11d6pts4",
        b"an84characterslonghumanreadablepartthatcontainsthetheexcludedcharactersbioandnumber11d6pts4",
        "TooLong",
        -1,
        "an84characterslonghumanreadablepartthatcontainsthetheexcludedcharactersbioandnumber1",
    ),
    (b"qyrz8wqd2c9m", b"qyrz8wqd2c9m", "NoSeparator", -1, "a"),
    (b"1qyrz8wqd2c9m", b"1qyrz8wqd2c9m", "EmptyHrp", -1, "a"),
    (b"y1b0jsk6g", b"y1b0jsk6g", "BadChar", 2, "y"),
    (b"lt1igcx5c0", b"lt1igcx5c0", "BadChar", 3, "lt"),
    (b"in1muywd", b"in1muywd", "TooShort", -1, "in"),
    (b"mm1crxm3i", b"mm1crxm3i", "BadChar", 8, "mm"),
    (b"au1s5cgom", b"au1s5cgom", "BadChar", 7, "au"),
    (b"M1VUXWEZ", b"M1VUXWEZ", "BadChecksum", -1, "M"),
    (b"16plkw9", b"16plkw9", "EmptyHrp", -1, "a"),
    (b"1p2gdwpf", b"1p2gdwpf", "EmptyHrp", -1, "a"),
]

# BIP-350 invalid padding segwit vectors (2).
BIP350_INVALID_PADDING = [
    ("bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7v07qwwzcrf", "bc", "m"),
    ("tb1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vpggkg4j", "tb", "m"),
]


def self_test():
    """Verifies this script's own Bech32/Bech32m code against every BIP-173 and BIP-350 vector."""
    for s in BIP173_VALID:
        err, _, hrp, words, var = bech32_decode_utf8(s.encode("utf-8"), BECH32_MAX_LEN)
        if err is not None or var != "b":
            raise RuntimeError(f"BIP-173 valid failed: {s!r} -> err={err} var={var}")
        re_lo = bech32_encode("b", hrp, words)
        if re_lo != s.lower():
            raise RuntimeError(f"BIP-173 re-encode failed: {s!r} -> {re_lo!r}")
        orig_hrp = s[: s.rfind("1")]
        if bech32_encode("b", orig_hrp, words) != s:
            raise RuntimeError(f"BIP-173 case-preserving encode failed: {s!r}")

    for s in BIP350_VALID:
        err, _, hrp, words, var = bech32_decode_utf8(s.encode("utf-8"), BECH32_MAX_LEN)
        if err is not None or var != "m":
            raise RuntimeError(f"BIP-350 valid failed: {s!r} -> err={err} var={var}")
        re_lo = bech32_encode("m", hrp, words)
        if re_lo != s.lower():
            raise RuntimeError(f"BIP-350 re-encode failed: {s!r} -> {re_lo!r}")
        orig_hrp = s[: s.rfind("1")]
        if bech32_encode("m", orig_hrp, words) != s:
            raise RuntimeError(f"BIP-350 case-preserving encode failed: {s!r}")

    for utf8_b, _, want_err, want_idx, _ in BIP173_INVALID + BIP350_INVALID:
        err, idx, _, _, _ = bech32_decode_utf8(utf8_b, BECH32_MAX_LEN)
        if err != want_err or idx != want_idx:
            raise RuntimeError(
                f"Invalid mismatch for {utf8_b!r}: got ({err}, {idx}), want ({want_err}, {want_idx})"
            )

    for s, want_hrp, want_var in BIP173_INVALID_PADDING + BIP350_INVALID_PADDING:
        err, _, hrp, words, var = bech32_decode_utf8(s.encode("utf-8"), BECH32_MAX_LEN)
        if err is not None or hrp != want_hrp or var != want_var:
            raise RuntimeError(f"Padding vector decode failed: {s!r}")
        out, perr = words_to_bytes(words[1:])
        if out is not None or perr != ("BadPadding", -1):
            raise RuntimeError(f"Padding vector did not fail with BadPadding: {s!r} -> {perr}")


def gen_bytes(label, n):
    return hashlib.shake_256(("vx_crypto bech32 " + label).encode("utf-8")).digest(n)


def main():
    self_test()
    print(HEADER)

    for idx, s in enumerate(BIP173_VALID, 1):
        raw = s.encode("utf-8")
        _, _, hrp, words, var = bech32_decode_utf8(raw, BECH32_MAX_LEN)
        b_out, b_err = words_to_bytes(words)
        bytes_ok = 1 if b_err is None else 0
        if bytes_ok and bytes_to_words(b_out) != words:
            raise RuntimeError(f"Round-trip failed for {s!r}")
        print(
            f"V B {idx} {var} {BECH32_MAX_LEN} {to_hex(raw)} {to_hex(hrp.encode('ascii'))} "
            f"{to_hex(words)} {bytes_ok} {to_hex(b_out or b'')}"
        )

    for idx, s in enumerate(BIP350_VALID, 1):
        raw = s.encode("utf-8")
        _, _, hrp, words, var = bech32_decode_utf8(raw, BECH32_MAX_LEN)
        b_out, b_err = words_to_bytes(words)
        bytes_ok = 1 if b_err is None else 0
        if bytes_ok and bytes_to_words(b_out) != words:
            raise RuntimeError(f"Round-trip failed for {s!r}")
        print(
            f"V M {idx} {var} {BECH32_MAX_LEN} {to_hex(raw)} {to_hex(hrp.encode('ascii'))} "
            f"{to_hex(words)} {bytes_ok} {to_hex(b_out or b'')}"
        )

    for idx, (utf8_b, raw_b, err, err_idx, s_hrp) in enumerate(BIP173_INVALID, 1):
        print(
            f"I B {idx} {BECH32_MAX_LEN} {to_hex(utf8_b)} {err} {err_idx} "
            f"{to_hex(s_hrp.encode('ascii'))} {to_hex(raw_b)}"
        )

    for idx, (utf8_b, raw_b, err, err_idx, s_hrp) in enumerate(BIP350_INVALID, 1):
        print(
            f"I M {idx} {BECH32_MAX_LEN} {to_hex(utf8_b)} {err} {err_idx} "
            f"{to_hex(s_hrp.encode('ascii'))} {to_hex(raw_b)}"
        )

    for idx, (s, hrp, var) in enumerate(BIP173_INVALID_PADDING, 1):
        print(f"P B {idx} {var} {to_hex(s.encode('ascii'))} {to_hex(hrp.encode('ascii'))}")

    for idx, (s, hrp, var) in enumerate(BIP350_INVALID_PADDING, 1):
        print(f"P M {idx} {var} {to_hex(s.encode('ascii'))} {to_hex(hrp.encode('ascii'))}")

    gen_num = 0
    lengths = list(range(0, 41)) + [1216]
    for hrp in ("age", "AGE-SECRET-KEY-"):
        for var in ("b", "m"):
            for length in lengths:
                gen_num += 1
                data = gen_bytes(f"{hrp}:{var}:{length}", length)
                words = bytes_to_words(data)
                encoded = bech32_encode(var, hrp, words)
                # Verify decode round-trip with no 90-char cap.
                err, _, d_hrp, d_words, d_var = bech32_decode_utf8(
                    encoded.encode("ascii"), len(encoded)
                )
                if err is not None or d_hrp != hrp.lower() or d_words != words or d_var != var:
                    raise RuntimeError(f"Generated vector check failed: {hrp} {var} {length}")
                rt, rerr = words_to_bytes(d_words)
                if rerr is not None or rt != data:
                    raise RuntimeError(f"Generated byte round-trip failed: {hrp} {var} {length}")
                print(
                    f"G {gen_num} {var} {to_hex(hrp.encode('ascii'))} "
                    f"{to_hex(data)} {to_hex(encoded.encode('ascii'))}"
                )


if __name__ == "__main__":
    main()
