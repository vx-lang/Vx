#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes packages/vx_crypto/tests/vectors/chacha20.txt, the test vectors that
tests/frontend/pass/packages/vx_crypto_chacha20.vx reads.

Usage: python3 -I chacha20.py > chacha20.txt

The script needs the Python package `cryptography`, which computes ChaCha20 with OpenSSL.

The file has the examples of RFC 8439 and draft-irtf-cfrg-xchacha-03, and vectors that this
project made. For a vector of this project, SHAKE-256 of a label gives the key, the nonce, the
counter and the message, and OpenSSL gives the output. The script computes each output again with
the plain Python ChaCha20 below. It stops when the two differ, or when an example of the RFC or
the draft gives another output.

Record format (one record per line, decimal integers, lowercase hex bytes, "-" for empty):
  Q <id> <a> <b> <c> <d> <in_words_hex> <out_words_hex>
    Quarter round test on a vector of big-endian 32-bit hex words (4 or 16 words).
  B <id> <key_hex> <nonce_hex> <counter> <block_hex>
    ChaCha20 block function test.
  E <id> <key_hex> <nonce_hex> <counter> <plaintext_hex> <ciphertext_hex>
    ChaCha20 encryption with a 12-byte nonce, from the block <counter> on.
  X <id> <key_hex> <nonce_hex> <counter> <plaintext_hex> <ciphertext_hex>
    XChaCha20 encryption with a 24-byte nonce, from the block <counter> on.
  H <id> <key_hex> <nonce_hex> <out_hex>
    HChaCha20 test.

An id starts with rfc8439:, xchacha: or vx:. vx: marks a vector of this project.
"""
import hashlib
import sys


# RFC 8439 section 2.1.1: quarter round on 4 words.
RFC8439_2_1_1 = (
    "rfc8439:2.1.1",
    0,
    1,
    2,
    3,
    "11111111010203049b8d6f4301234567",
    "ea2a92f4cb1cf8ce4581472e5881c4bb",
)

# RFC 8439 section 2.2.1: quarter round (2, 7, 8, 13) on a 16-word state.
RFC8439_2_2_1 = (
    "rfc8439:2.2.1",
    2,
    7,
    8,
    13,
    (
        "879531e0c5ecf37d516461b1c9a62f8a"
        "44c20ef33390af7fd9fc690b2a5f714c"
        "53372767b00a5631974c541a359e9963"
        "5c9710613d6316892098d9d691dbd320"
    ),
    (
        "879531e0c5ecf37dbdb886dcc9a62f8a"
        "44c20ef33390af7fd9fc690bcfacafd2"
        "e46bea80b00a5631974c541a359e9963"
        "5c971061ccc07c792098d9d691dbd320"
    ),
)

# RFC 8439 section 2.3.2 and Appendix A.1: ChaCha20 block function test vectors.
RFC8439_BLOCK_VECTORS = [
    # RFC 8439 section 2.3.2
    (
        "rfc8439:2.3.2",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        "000000090000004a00000000",
        1,
        (
            "10f1e7e4d13b5915500fdd1fa32071c4"
            "c7d1f4c733c068030422aa9ac3d46c4e"
            "d2826446079faa0914c2d705d98b02a2"
            "b5129cd1de164eb9cbd083e8a2503c4e"
        ),
    ),
    # RFC 8439 Appendix A.1, Test Vector #1
    (
        "rfc8439:A.1#1",
        "00" * 32,
        "00" * 12,
        0,
        (
            "76b8e0ada0f13d90405d6ae55386bd28"
            "bdd219b8a08ded1aa836efcc8b770dc7"
            "da41597c5157488d7724e03fb8d84a37"
            "6a43b8f41518a11cc387b669b2ee6586"
        ),
    ),
    # RFC 8439 Appendix A.1, Test Vector #2
    (
        "rfc8439:A.1#2",
        "00" * 32,
        "00" * 12,
        1,
        (
            "9f07e7be5551387a98ba977c732d080d"
            "cb0f29a048e3656912c6533e32ee7aed"
            "29b721769ce64e43d57133b074d839d5"
            "31ed1f28510afb45ace10a1f4b794d6f"
        ),
    ),
    # RFC 8439 Appendix A.1, Test Vector #3
    (
        "rfc8439:A.1#3",
        "00" * 31 + "01",
        "00" * 12,
        1,
        (
            "3aeb5224ecf849929b9d828db1ced4dd"
            "832025e8018b8160b82284f3c949aa5a"
            "8eca00bbb4a73bdad192b5c42f73f2fd"
            "4e273644c8b36125a64addeb006c13a0"
        ),
    ),
    # RFC 8439 Appendix A.1, Test Vector #4
    (
        "rfc8439:A.1#4",
        "00ff" + "00" * 30,
        "00" * 12,
        2,
        (
            "72d54dfbf12ec44b362692df94137f32"
            "8fea8da73990265ec1bbbea1ae9af0ca"
            "13b25aa26cb4a648cb9b9d1be65b2c09"
            "24a66c54d545ec1b7374f4872e99f096"
        ),
    ),
    # RFC 8439 Appendix A.1, Test Vector #5
    (
        "rfc8439:A.1#5",
        "00" * 32,
        "00" * 11 + "02",
        0,
        (
            "c2c64d378cd536374ae204b9ef933fcd"
            "1a8b2288b3dfa49672ab765b54ee27c7"
            "8a970e0e955c14f3a88e741b97c286f7"
            "5f8fc299e8148362fa198a39531bed6d"
        ),
    ),
]

# RFC 8439 section 2.4.2 and Appendix A.2: ChaCha20 encryption test vectors.
RFC8439_ENC_VECTORS = [
    # RFC 8439 section 2.4.2 ("Sunscreen", 114 bytes)
    (
        "rfc8439:2.4.2",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        "000000000000004a00000000",
        1,
        (
            b"Ladies and Gentlemen of the class of '99: If I could offer you "
            b"only one tip for the future, sunscreen would be it."
        ).hex(),
        (
            "6e2e359a2568f98041ba0728dd0d6981"
            "e97e7aec1d4360c20a27afccfd9fae0b"
            "f91b65c5524733ab8f593dabcd62b357"
            "1639d624e65152ab8f530c359f0861d8"
            "07ca0dbf500d6a6156a38e088a22b65e"
            "52bc514d16ccf806818ce91ab7793736"
            "5af90bbf74a35be6b40b8eedf2785e42"
            "874d"
        ),
    ),
    # RFC 8439 Appendix A.2, Test Vector #1 (64 zero bytes, counter 1)
    (
        "rfc8439:A.2#1",
        "00" * 32,
        "00" * 12,
        1,
        "00" * 64,
        (
            "9f07e7be5551387a98ba977c732d080d"
            "cb0f29a048e3656912c6533e32ee7aed"
            "29b721769ce64e43d57133b074d839d5"
            "31ed1f28510afb45ace10a1f4b794d6f"
        ),
    ),
    # RFC 8439 Appendix A.2, Test Vector #2 (375 bytes, IETF Contribution text)
    (
        "rfc8439:A.2#2",
        "00" * 31 + "01",
        "00" * 11 + "02",
        1,
        (
            b'Any submission to the IETF intended by the Contributor for '
            b'publication as all or part of an IETF Internet-Draft or RFC and '
            b'any statement made within the context of an IETF activity is '
            b'considered an "IETF Contribution". Such statements include oral '
            b'statements in IETF sessions, as well as written and electronic '
            b'communications made at any time or place, which are addressed to'
        ).hex(),
        (
            "a3fbf07df3fa2fde4f376ca23e827370"
            "41605d9f4f4f57bd8cff2c1d4b7955ec"
            "2a97948bd3722915c8f3d337f7d37005"
            "0e9e96d647b7c39f56e031ca5eb6250d"
            "4042e02785ececfa4b4bb5e8ead0440e"
            "20b6e8db09d881a7c6132f420e527950"
            "42bdfa7773d8a9051447b3291ce1411c"
            "680465552aa6c405b7764d5e87bea85a"
            "d00f8449ed8f72d0d662ab052691ca66"
            "424bc86d2df80ea41f43abf937d3259d"
            "c4b2d0dfb48a6c9139ddd7f76966e928"
            "e635553ba76c5c879d7b35d49eb2e62b"
            "0871cdac638939e25e8a1e0ef9d5280f"
            "a8ca328b351c3c765989cbcf3daa8b6c"
            "cc3aaf9f3979c92b3720fc88dc95ed84"
            "a1be059c6499b9fda236e7e818b04b0b"
            "c39c1e876b193bfe5569753f88128cc0"
            "8aaa9b63d1a16f80ef2554d7189c411f"
            "5869ca52c5b83fa36ff216b9c1d30062"
            "bebcfd2dc5bce0911934fda79a86f6e6"
            "98ced759c3ff9b6477338f3da4f9cd85"
            "14ea9982ccafb341b2384dd902f3d1ab"
            "7ac61dd29c6f21ba5b862f3730e37cfdc"
            "4fd806c22f221"
        ),
    ),
    # RFC 8439 Appendix A.2, Test Vector #3 (127 bytes, Jabberwocky, counter 42)
    (
        "rfc8439:A.2#3",
        "1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0",
        "000000000000000000000002",
        42,
        (
            b"'Twas brillig, and the slithy toves\n"
            b"Did gyre and gimble in the wabe:\n"
            b"All mimsy were the borogoves,\n"
            b"And the mome raths outgrabe."
        ).hex(),
        (
            "62e6347f95ed87a45ffae7426f27a1df"
            "5fb69110044c0d73118effa95b01e5cf"
            "166d3df2d721caf9b21e5fb14c616871"
            "fd84c54f9d65b283196c7fe4f60553eb"
            "f39c6402c42234e32a356b3e764312a6"
            "1a5532055716ead6962568f87d3f3f77"
            "04c6a8d1bcd1bf4d50d6154b6da731b1"
            "87b58dfd728afa36757a797ac188d1"
        ),
    ),
]

# draft-irtf-cfrg-xchacha-03 Appendix A.2.2: XChaCha20 encryption test vector.
XCHACHA_ENC_VECTORS = [
    # draft-irtf-cfrg-xchacha-03 Appendix A.2.2 (XChaCha20 with block counter = 1, 304 bytes)
    (
        "xchacha:A.2.2",
        "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f",
        "404142434445464748494a4b4c4d4e4f5051525354555658",
        1,
        (
            b'The dhole (pronounced "dole") is also known as the Asiatic wild '
            b'dog, red dog, and whistling dog. It is about the size of a German '
            b'shepherd but looks more like a long-legged fox. This highly '
            b'elusive and skilled jumper is classified with wolves, coyotes, '
            b'jackals, and foxes in the taxonomic family Canidae.'
        ).hex(),
        (
            "7d0a2e6b7f7c65a236542630294e063b"
            "7ab9b555a5d5149aa21e4ae1e4fbce87"
            "ecc8e08a8b5e350abe622b2ffa617b20"
            "2cfad72032a3037e76ffdcdc4376ee05"
            "3a190d7e46ca1de04144850381b9cb29"
            "f051915386b8a710b8ac4d027b8b050f"
            "7cba5854e028d564e453b8a968824173"
            "fc16488b8970cac828f11ae53cabd201"
            "12f87107df24ee6183d2274fe4c8b148"
            "5534ef2c5fbc1ec24bfc3663efaa08bc"
            "047d29d25043532db8391a8a3d776bf4"
            "372a6955827ccb0cdd4af403a7ce4c63"
            "d595c75a43e045f0cce1f29c8b93bd65"
            "afc5974922f214a40b7c402cdb91ae73"
            "c0b63615cdad0480680f16515a7ace9d"
            "39236464328a37743ffc28f4ddb324f4"
            "d0f5bbdc270c65b1749a6efff1fbaa09"
            "536175ccd29fb9e6057b307320d31683"
            "8a9c71f70b5b5907a66f7ea49aadc409"
        ),
    ),
]

# draft-irtf-cfrg-xchacha-03 section 2.2.1: HChaCha20 test vector.
HCHACHA20_VECTORS = [
    (
        "xchacha:2.2.1",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
        "000000090000004a0000000031415927",
        "82413b4227b27bfed30e42508a877d73a0f9e4d58a74a853c12ec41326d3ecdc",
    ),
]


MASK = 0xFFFFFFFF
SIGMA = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)


def rotl(v, n):
    return ((v << n) | (v >> (32 - n))) & MASK


def quarter_round(s, a, b, c, d):
    s[a] = (s[a] + s[b]) & MASK
    s[d] = rotl(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & MASK
    s[b] = rotl(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b]) & MASK
    s[d] = rotl(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & MASK
    s[b] = rotl(s[b] ^ s[c], 7)


def words(b):
    return [int.from_bytes(b[i:i + 4], "little") for i in range(0, len(b), 4)]


def rounds(s):
    for _ in range(10):
        quarter_round(s, 0, 4, 8, 12)
        quarter_round(s, 1, 5, 9, 13)
        quarter_round(s, 2, 6, 10, 14)
        quarter_round(s, 3, 7, 11, 15)
        quarter_round(s, 0, 5, 10, 15)
        quarter_round(s, 1, 6, 11, 12)
        quarter_round(s, 2, 7, 8, 13)
        quarter_round(s, 3, 4, 9, 14)


def block(key, nonce, counter):
    """The ChaCha20 block function of RFC 8439 section 2.3."""
    start = list(SIGMA) + words(key) + [counter] + words(nonce)
    s = list(start)
    rounds(s)
    return b"".join(((x + y) & MASK).to_bytes(4, "little") for x, y in zip(s, start))


def hchacha20(key, nonce16):
    """HChaCha20 of draft-irtf-cfrg-xchacha-03 section 2.2."""
    s = list(SIGMA) + words(key) + words(nonce16)
    rounds(s)
    return b"".join(x.to_bytes(4, "little") for x in s[0:4] + s[12:16])


def python_xor(key, nonce, counter, data):
    """ChaCha20 with a 12-byte nonce, or XChaCha20 with a 24-byte nonce."""
    if len(nonce) == 24:
        key, nonce = hchacha20(key, nonce[:16]), bytes(4) + nonce[16:]
    out = bytearray()
    for i in range(0, len(data), 64):
        stream = block(key, nonce, counter + i // 64)
        out += bytes(x ^ y for x, y in zip(data[i:i + 64], stream))
    return bytes(out)


def openssl_xor(key, nonce, counter, data):
    """The same as python_xor, with the ChaCha20 of OpenSSL. Only HChaCha20 is Python."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

    if len(nonce) == 24:
        key, nonce = hchacha20(key, nonce[:16]), bytes(4) + nonce[16:]
    enc = Cipher(algorithms.ChaCha20(key, counter.to_bytes(4, "little") + nonce), mode=None).encryptor()
    return enc.update(data) + enc.finalize()


def xor_both(key, nonce, counter, data):
    """The output of OpenSSL, after a check that the Python ChaCha20 gives the same."""
    assert counter + (len(data) + 63) // 64 <= 1 << 32, "the vector needs a block past 2^32 - 1"
    got = openssl_xor(key, nonce, counter, data)
    if got != python_xor(key, nonce, counter, data):
        sys.exit(f"OpenSSL and the Python ChaCha20 differ for counter {counter}, {len(data)} bytes")
    return got


def shake(label, n):
    return hashlib.shake_256(("vx_crypto chacha20 " + label).encode()).digest(n)


# The message lengths of the vectors of this project. They cover the lengths just below, at and
# above a multiple of 64 bytes (one block) and of 256 bytes (the four blocks of the main loop).
CHACHA_LENGTHS = [
    0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 191, 192, 193,
    255, 256, 257, 300, 319, 320, 321, 383, 384, 385, 447, 448, 449, 511, 512, 513, 575, 576,
    577, 700, 767, 768, 769, 1000, 1023, 1024, 1025, 1100,
]
XCHACHA_LENGTHS = [0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1000, 1025]


def counter_for(index, label, length):
    """Block counter 0 for a third of the vectors, a small counter for a third, and a counter
    near 2^32 - 1 for the rest. Such a vector ends at most 2 blocks before the last block."""
    blocks = (length + 63) // 64
    pick = int.from_bytes(shake(label + " counter", 4), "little")
    if index % 3 == 0:
        return 0
    if index % 3 == 1:
        return pick % 1000
    return min(MASK, (1 << 32) - blocks - pick % 3)


def made_vectors(kind, lengths, nonce_bytes):
    out = []
    for i, n in enumerate(lengths):
        label = f"{kind} {i}"
        key = shake(label + " key", 32)
        nonce = shake(label + " nonce", nonce_bytes)
        counter = counter_for(i, label, n)
        msg = shake(label + " message", n)
        out.append((f"vx:{i + 1}", key.hex(), nonce.hex(), counter, msg.hex(), xor_both(key, nonce, counter, msg).hex()))
    return out


def fmt_hex(h):
    return h.lower() if h else "-"


def main():
    if len(sys.argv) != 1:
        sys.exit(__doc__)

    # Each example of the RFC and of the draft must give its output in both ChaCha20 versions.
    for vid, a, b, c, d, inp, out in (RFC8439_2_1_1, RFC8439_2_2_1):
        s = [int(inp[i:i + 8], 16) for i in range(0, len(inp), 8)]
        quarter_round(s, a, b, c, d)
        assert "".join(f"{x:08x}" for x in s) == out, vid
    for vid, key, nonce, ctr, blk in RFC8439_BLOCK_VECTORS:
        assert block(bytes.fromhex(key), bytes.fromhex(nonce), ctr).hex() == blk, vid
        assert xor_both(bytes.fromhex(key), bytes.fromhex(nonce), ctr, bytes(64)).hex() == blk, vid
    for vid, key, nonce, ctr, pt, ct in RFC8439_ENC_VECTORS + XCHACHA_ENC_VECTORS:
        assert xor_both(bytes.fromhex(key), bytes.fromhex(nonce), ctr, bytes.fromhex(pt)).hex() == ct, vid
    for vid, key, nonce, out in HCHACHA20_VECTORS:
        assert hchacha20(bytes.fromhex(key), bytes.fromhex(nonce)).hex() == out, vid

    # The last block that a 32-bit counter reaches, for the tests at the end of the key stream.
    last = ("vx:last", "00" * 32, "00" * 12, MASK, xor_both(bytes(32), bytes(12), MASK, bytes(64)).hex())

    lines = [
        "# Test vectors for packages/vx_crypto/chacha20.vx.",
        "# Generated by packages/vx_crypto/tests/vectors/chacha20.py.",
        "#",
        "# Sources:",
        "# - RFC 8439, ChaCha20 and Poly1305 for IETF Protocols, sections 2.1.1, 2.2.1,",
        "#   2.3.2, 2.4.2, Appendix A.1, and Appendix A.2 (IETF Trust).",
        "# - draft-irtf-cfrg-xchacha-03, section 2.2.1 and Appendix A.2.2 (IETF Trust).",
        "# - vx: vectors of this project. SHAKE-256 gives the inputs, and OpenSSL the outputs.",
    ]

    for rec in (RFC8439_2_1_1, RFC8439_2_2_1):
        vid, a, b, c, d, inp, out = rec
        lines.append(f"Q {vid} {a} {b} {c} {d} {fmt_hex(inp)} {fmt_hex(out)}")

    for vid, key, nonce, ctr, blk in RFC8439_BLOCK_VECTORS + [last]:
        lines.append(f"B {vid} {fmt_hex(key)} {fmt_hex(nonce)} {ctr} {fmt_hex(blk)}")

    for vid, key, nonce, ctr, pt, ct in RFC8439_ENC_VECTORS + made_vectors("chacha20", CHACHA_LENGTHS, 12):
        lines.append(f"E {vid} {fmt_hex(key)} {fmt_hex(nonce)} {ctr} {fmt_hex(pt)} {fmt_hex(ct)}")

    for vid, key, nonce, ctr, pt, ct in XCHACHA_ENC_VECTORS + made_vectors("xchacha20", XCHACHA_LENGTHS, 24):
        lines.append(f"X {vid} {fmt_hex(key)} {fmt_hex(nonce)} {ctr} {fmt_hex(pt)} {fmt_hex(ct)}")

    for vid, key, nonce, out in HCHACHA20_VECTORS:
        lines.append(f"H {vid} {fmt_hex(key)} {fmt_hex(nonce)} {fmt_hex(out)}")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
