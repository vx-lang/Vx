# vx_crypto

CPU cryptography in Vx. The package gives ChaCha20, XChaCha20, HChaCha20, Poly1305,
ChaCha20-Poly1305, XChaCha20-Poly1305, AES, and AES-GCM. It also gives HMAC, HKDF, PBKDF2, scrypt,
the BLAKE2b, BLAKE2s, BLAKE2Xb, and BLAKE2Xs hash functions, Ed25519 signatures, and Bech32.

## Modules

| File | What it gives | Standard |
| --- | --- | --- |
| `chacha20.vx` | ChaCha20 and XChaCha20 stream ciphers, the ChaCha20 block function, and HChaCha20 | RFC 8439 sections 2.1 to 2.4, draft-irtf-cfrg-xchacha-03 sections 2.2 and 2.3 |
| `poly1305.vx` | Poly1305 one-time message authentication code, one-shot and streaming | RFC 8439 section 2.5 |
| `aead.vx` | ChaCha20-Poly1305 and XChaCha20-Poly1305 authenticated encryption with associated data | RFC 8439 sections 2.6 and 2.8, draft-irtf-cfrg-xchacha-03 section 2.3 |
| `aes.vx` | AES-128, AES-192, and AES-256 forward block cipher and CTR32 keystream on bit planes | NIST FIPS 197 sections 3.4, 5.1, and 5.2, NIST SP 800-38D sections 6.2 and 6.5 |
| `gcm.vx` | AES-128-GCM, AES-192-GCM, and AES-256-GCM authenticated encryption with associated data | NIST SP 800-38D sections 6 and 7 |
| `hmac.vx` | HMAC with SHA-224, SHA-256, SHA-384, and SHA-512, one-shot and streaming, plus constant-time byte compare | RFC 2104 section 2, FIPS 198-1 section 4 |
| `hkdf.vx` | HKDF-Extract, HKDF-Expand, one-shot HKDF, and streaming `HkdfReader` | RFC 5869 sections 2.2 and 2.3 |
| `pbkdf2.vx` | PBKDF2 with HMAC-SHA-2 | RFC 8018 section 5.2 |
| `scrypt.vx` | scrypt memory-hard key derivation function, plus Salsa20/8, BlockMix, and ROMix helpers | RFC 7914 sections 2 to 6 |
| `blake2b.vx` | BLAKE2b hash and MAC, one-shot and streaming, and the BLAKE2Xb extendable output function | RFC 7693 sections 2 and 3, BLAKE2X note |
| `blake2s.vx` | BLAKE2s hash and MAC, one-shot and streaming, and the BLAKE2Xs extendable output function | RFC 7693 sections 2 and 3, BLAKE2X note |
| `ed25519.vx` | Ed25519, Ed25519ctx, and Ed25519ph signatures | RFC 8032 section 5.1 |
| `edwards25519.vx` | Points of the edwards25519 curve, for `ed25519.vx` | RFC 8032 section 5.1 |
| `scalar25519.vx` | Scalars modulo the group order L, for `ed25519.vx` | RFC 8032 section 5.1, Barrett reduction (Handbook of Applied Cryptography, Algorithm 14.42) |
| `field25519.vx` | Arithmetic in GF(2^255 - 19), for `ed25519.vx` | RFC 8032 section 5.1 |

## Public interface

Keys are `&Slice<Secret<u8>>`. Secret outputs are `SecretBytes` (`std::ct_bytes`), which wipe
their memory on `Drop`. Constant-time Boolean results are `Choice` (`core::ct`). Plaintext,
ciphertext, nonces, and associated data are `&Slice<u8>` and `Vec<u8>`.

### `vx_crypto::chacha20`

| Item | Signature | Description |
| --- | --- | --- |
| `CHACHA_KEY_BYTES` | `pub const CHACHA_KEY_BYTES : i32 = 32` | Key length in bytes |
| `CHACHA_NONCE_BYTES` | `pub const CHACHA_NONCE_BYTES : i32 = 12` | RFC 8439 ChaCha20 nonce length in bytes |
| `CHACHA_XNONCE_BYTES` | `pub const CHACHA_XNONCE_BYTES : i32 = 24` | XChaCha20 nonce length in bytes |
| `CHACHA_BLOCK_BYTES` | `pub const CHACHA_BLOCK_BYTES : i32 = 64` | Keystream block length in bytes |
| `ChaChaError` | `pub enum ChaChaError { BadKeyLength, BadNonceLength, CounterOverflow, CounterDecrease }` | Errors from ChaCha20, XChaCha20, and HChaCha20 |
| `quarter_round` | `pub fn quarter_round(state : &mut Vec<u32>, a : i32, b : i32, c : i32, d : i32) -> void` | RFC 8439 quarter round on four words of `state` |
| `block` | `pub fn block(key : &Slice<Secret<u8>>, nonce : &Slice<u8>, counter : u32) -> Result<SecretBytes, ChaChaError>` | One 64-byte ChaCha20 keystream block |
| `hchacha20` | `pub fn hchacha20(key : &Slice<Secret<u8>>, nonce : &Slice<u8>) -> Result<SecretBytes, ChaChaError>` | 32-byte subkey from a 32-byte key and 16-byte nonce |
| `ChaCha20::new` | `pub fn new(key : &Slice<Secret<u8>>, nonce : &Slice<u8>) -> Result<ChaCha20, ChaChaError>` | ChaCha20 stream cipher (12-byte nonce only) |
| `ChaCha20::new_x` | `pub fn new_x(key : &Slice<Secret<u8>>, nonce : &Slice<u8>) -> Result<ChaCha20, ChaChaError>` | XChaCha20 stream cipher (24-byte nonce only) |
| `ChaCha20::set_counter` | `pub fn set_counter(self : &mut ChaCha20, counter : u32) -> Result<void, ChaChaError>` | Sets the 32-bit block counter and drops buffered keystream bytes |
| `ChaCha20::xor_key_stream` | `pub fn xor_key_stream(self : &mut ChaCha20, src : &Slice<u8>, dst : &mut Vec<u8>) -> Result<void, ChaChaError>` | XORs `src` with the keystream and appends to `dst` |
| `ChaCha20::xor_in_place` | `pub fn xor_in_place(self : &mut ChaCha20, data : &mut Vec<u8>) -> Result<void, ChaChaError>` | XORs `data` in place with the keystream |

### `vx_crypto::poly1305`

| Item | Signature | Description |
| --- | --- | --- |
| `POLY1305_KEY_BYTES` | `pub const POLY1305_KEY_BYTES : i32 = 32` | One-time key length in bytes |
| `POLY1305_TAG_BYTES` | `pub const POLY1305_TAG_BYTES : i32 = 16` | Authentication tag length in bytes |
| `Poly1305Error` | `pub enum Poly1305Error { BadKeyLength, Finished }` | Errors from Poly1305 operations |
| `poly1305` | `pub fn poly1305(key : &Slice<Secret<u8>>, msg : &Slice<u8>) -> Result<SecretBytes, Poly1305Error>` | Computes the 16-byte Poly1305 tag in one call |
| `poly1305_verify` | `pub fn poly1305_verify(key : &Slice<Secret<u8>>, msg : &Slice<u8>, tag : &Slice<u8>) -> Result<Choice, Poly1305Error>` | Verifies `tag` against `msg` in constant time |
| `Poly1305::new` | `pub fn new(key : &Slice<Secret<u8>>) -> Result<Poly1305, Poly1305Error>` | Streaming Poly1305 state for a 32-byte one-time key |
| `Poly1305::update` | `pub fn update(self : &mut Poly1305, msg : &Slice<u8>) -> Result<void, Poly1305Error>` | Absorbs bytes into the streaming state |
| `Poly1305::finish` | `pub fn finish(self : &mut Poly1305) -> Result<SecretBytes, Poly1305Error>` | Finalizes the tag and wipes the accumulator |

### `vx_crypto::aead`

| Item | Signature | Description |
| --- | --- | --- |
| `AEAD_KEY_BYTES` | `pub const AEAD_KEY_BYTES : i32 = 32` | AEAD key length in bytes |
| `AEAD_TAG_BYTES` | `pub const AEAD_TAG_BYTES : i32 = 16` | AEAD tag length in bytes |
| `AEAD_MAX_PLAINTEXT_BYTES` | `pub const AEAD_MAX_PLAINTEXT_BYTES : i64 = 274877906880` | Maximum plaintext length: `(2^32 - 1) * 64` bytes |
| `AeadError` | `pub enum AeadError { BadKeyLength, BadNonceLength, TooLong, Authentication }` | Errors from `seal`, `open`, `xseal`, and `xopen` |
| `seal` | `pub fn seal(key : &Slice<Secret<u8>>, nonce : &Slice<u8>, plaintext : &Slice<u8>, ad : &Slice<u8>) -> Result<Vec<u8>, AeadError>` | ChaCha20-Poly1305 (12-byte nonce only): encrypts `plaintext` and authenticates `ad`, returning ciphertext followed by a 16-byte tag |
| `open` | `pub fn open(key : &Slice<Secret<u8>>, nonce : &Slice<u8>, ciphertext : &Slice<u8>, ad : &Slice<u8>) -> Result<Vec<u8>, AeadError>` | ChaCha20-Poly1305 (12-byte nonce only): verifies the tag in constant time before decrypting and returning plaintext |
| `xseal` | `pub fn xseal(key : &Slice<Secret<u8>>, nonce : &Slice<u8>, plaintext : &Slice<u8>, ad : &Slice<u8>) -> Result<Vec<u8>, AeadError>` | XChaCha20-Poly1305 (24-byte nonce only): encrypts `plaintext` and authenticates `ad`, returning ciphertext followed by a 16-byte tag |
| `xopen` | `pub fn xopen(key : &Slice<Secret<u8>>, nonce : &Slice<u8>, ciphertext : &Slice<u8>, ad : &Slice<u8>) -> Result<Vec<u8>, AeadError>` | XChaCha20-Poly1305 (24-byte nonce only): verifies the tag in constant time before decrypting and returning plaintext |

ChaCha20 (`ChaCha20::new`, `seal`, `open`) and XChaCha20 (`ChaCha20::new_x`, `xseal`, `xopen`)
are separate functions. `ChaCha20::new`, `seal`, and `open` accept only a 12-byte nonce, and
`ChaCha20::new_x`, `xseal`, and `xopen` accept only a 24-byte nonce. Any other nonce length gives
`BadNonceLength`. They do not select the variant from the nonce length because HChaCha20 returns
words 0..3 and 12..15 of the ChaCha20 rounds, and a ChaCha20 block adds only public words to those
same words. If one function accepted both lengths, one known plaintext block of a 12-byte-nonce
message would reveal an XChaCha20 subkey, exposing the XChaCha20 keystream and letting an attacker
forge 24-byte-nonce messages under the same key.

### `vx_crypto::hmac`

| Item | Signature | Description |
| --- | --- | --- |
| `HMAC_MIN_TAG_BYTES` | `pub const HMAC_MIN_TAG_BYTES : i32 = 16` | Shortest tag length that `hmac_verify` accepts, in bytes |
| `HashKind` | `pub enum HashKind { Sha224, Sha256, Sha384, Sha512 }` | SHA-2 hash function under HMAC, HKDF, and PBKDF2 |
| `HmacError` | `pub enum HmacError { Finished }` | Error from `Hmac::update` or `Hmac::finish` after `finish` |
| `output_bytes` | `pub fn output_bytes(kind : HashKind) -> i32` | Hash output length in bytes (28, 32, 48, or 64) |
| `block_bytes` | `pub fn block_bytes(kind : HashKind) -> i32` | Hash block length in bytes (64 or 128) |
| `Hmac::new` | `pub fn new(kind : HashKind, key : &Slice<Secret<u8>>) -> Hmac` | Streaming HMAC state for `kind` and `key` |
| `Hmac::update` | `pub fn update(self : &mut Hmac, msg : &Slice<u8>) -> Result<void, HmacError>` | Absorbs message bytes into the streaming state |
| `Hmac::finish` | `pub fn finish(self : &mut Hmac) -> Result<SecretBytes, HmacError>` | Returns the HMAC tag and marks the state finished |
| `Hmac::reset` | `pub fn reset(self : &mut Hmac) -> void` | Resets the state to the same key and an empty message |
| `hmac` | `pub fn hmac(kind : HashKind, key : &Slice<Secret<u8>>, msg : &Slice<u8>) -> SecretBytes` | Computes the HMAC tag of `msg` in one call |
| `hmac_verify` | `pub fn hmac_verify(kind : HashKind, key : &Slice<Secret<u8>>, msg : &Slice<u8>, tag : &Slice<u8>) -> Choice` | Verifies `tag` (16 bytes up to hash output length) in constant time |
| `ct_equal` | `pub fn ct_equal(a : &Slice<u8>, b : &Slice<u8>) -> Choice` | Constant-time equality of two byte slices |

### `vx_crypto::hkdf`

| Item | Signature | Description |
| --- | --- | --- |
| `HKDF_MAX_BLOCKS` | `pub const HKDF_MAX_BLOCKS : i32 = 255` | Maximum HMAC blocks that HKDF-Expand produces |
| `HkdfError` | `pub enum HkdfError { TooLong }` | Error when requested output length is negative or exceeds the remaining 255-block limit |
| `max_output_bytes` | `pub fn max_output_bytes(kind : HashKind) -> i32` | Maximum HKDF output length in bytes (`255 * output_bytes(kind)`) |
| `hkdf_extract` | `pub fn hkdf_extract(kind : HashKind, salt : &Slice<u8>, ikm : &Slice<Secret<u8>>) -> SecretBytes` | Computes `HKDF-Extract(salt, ikm) -> PRK` |
| `hkdf_expand` | `pub fn hkdf_expand(kind : HashKind, prk : &Slice<Secret<u8>>, info : &Slice<u8>, length : i32) -> Result<SecretBytes, HkdfError>` | Computes `HKDF-Expand(prk, info, length) -> OKM` |
| `hkdf` | `pub fn hkdf(kind : HashKind, salt : &Slice<u8>, ikm : &Slice<Secret<u8>>, info : &Slice<u8>, length : i32) -> Result<SecretBytes, HkdfError>` | Runs `hkdf_extract` followed by `hkdf_expand` |
| `HkdfReader::new` | `pub fn new(kind : HashKind, salt : &Slice<u8>, ikm : &Slice<Secret<u8>>, info : &Slice<u8>) -> HkdfReader` | Streaming reader after `hkdf_extract` |
| `HkdfReader::from_prk` | `pub fn from_prk(kind : HashKind, prk : &Slice<Secret<u8>>, info : &Slice<u8>) -> HkdfReader` | Streaming reader from an existing pseudorandom key |
| `HkdfReader::remaining` | `pub fn remaining(self : &HkdfReader) -> i32` | Unread bytes left before the 255-block limit |
| `HkdfReader::read` | `pub fn read(self : &mut HkdfReader, n : i32) -> Result<SecretBytes, HkdfError>` | Reads `n` bytes of derived keying material |

### `vx_crypto::pbkdf2`

| Item | Signature | Description |
| --- | --- | --- |
| `PBKDF2_MAX_OUTPUT_BYTES` | `pub const PBKDF2_MAX_OUTPUT_BYTES : i32 = 4194304` | Maximum public output length (4 MiB) |
| `KdfError` | `pub enum KdfError { BadParameters, TooMuchMemory }` | Errors from PBKDF2 and scrypt |
| `pbkdf2` | `pub fn pbkdf2(kind : HashKind, password : &Slice<Secret<u8>>, salt : &Slice<u8>, iterations : i32, length : i32) -> Result<SecretBytes, KdfError>` | Derives `length` bytes from `password` and `salt` in `iterations` HMAC rounds |

### `vx_crypto::scrypt`

| Item | Signature | Description |
| --- | --- | --- |
| `SCRYPT_MAX_MEMORY_BYTES` | `pub const SCRYPT_MAX_MEMORY_BYTES : i64 = 1073741824` | Memory limit (1 GiB) on the ROMix table (`128 * r * N`) and on block `B` (`128 * r * p`) |
| `SCRYPT_MIN_LOG_N` | `pub const SCRYPT_MIN_LOG_N : i32 = 1` | Smallest allowed `log_n` (`N = 2^log_n`) |
| `SCRYPT_MAX_LOG_N` | `pub const SCRYPT_MAX_LOG_N : i32 = 30` | Largest allowed `log_n` |
| `check_scrypt_parameters` | `pub fn check_scrypt_parameters(log_n : i32, r : i32, p : i32, length : i32) -> Result<void, KdfError>` | Checks RFC 7914 section 2 parameter rules and `SCRYPT_MAX_MEMORY_BYTES` |
| `scrypt` | `pub fn scrypt(password : &Slice<Secret<u8>>, salt : &Slice<u8>, log_n : i32, r : i32, p : i32, length : i32) -> Result<SecretBytes, KdfError>` | Derives `length` bytes from `password` and `salt` with `N = 2^log_n`, `r`, and `p` |
| `salsa20_8` | `pub fn salsa20_8(block : &mut Vec<u32>) -> void` | RFC 7914 section 3 Salsa20/8 core on 16 words in place (public for test vectors) |
| `block_mix` | `pub fn block_mix(b : &Vec<u32>, r : i32) -> Vec<u32>` | RFC 7914 section 4 BlockMix on `32 * r` words (public for test vectors) |
| `ro_mix` | `pub fn ro_mix(b : &Vec<u32>, r : i32, log_n : i32) -> Vec<u32>` | RFC 7914 section 5 ROMix on `32 * r` words (public for test vectors) |

### `vx_crypto::blake2b`

| Item | Signature | Description |
| --- | --- | --- |
| `BLAKE2B_BLOCK_BYTES` | `pub const BLAKE2B_BLOCK_BYTES : i32 = 128` | Message block length in bytes |
| `BLAKE2B_MAX_BYTES` | `pub const BLAKE2B_MAX_BYTES : i32 = 64` | Largest digest length in bytes |
| `BLAKE2B_MAX_KEY_BYTES` | `pub const BLAKE2B_MAX_KEY_BYTES : i32 = 64` | Largest key length in bytes |
| `BLAKE2B_XOF_MAX_UNKNOWN_BYTES` | `pub const BLAKE2B_XOF_MAX_UNKNOWN_BYTES : u64 = 274877906944` | Largest BLAKE2Xb output in unknown-length mode: 2^32 pieces of 64 bytes (256 GiB) |
| `BLAKE2X_UNKNOWN_LENGTH` | `pub const BLAKE2X_UNKNOWN_LENGTH : i32 = 0` | XOF length for an output of unknown length (Go's `OutputLengthUnknown`) |
| `Blake2Error` | `pub enum Blake2Error { BadSize, BadKeyLength, KeyRequired, Finished, TooLong }` | Errors from BLAKE2b, BLAKE2s, BLAKE2Xb, and BLAKE2Xs |
| `Blake2b::new` | `pub fn new(size : i32, key : &Slice<Secret<u8>>) -> Result<Blake2b, Blake2Error>` | Streaming state for a `size`-byte digest (1 to 64) and a key of 0 to 64 bytes. An empty key gives an unkeyed hash |
| `Blake2b::update` | `pub fn update(self : &mut Blake2b, msg : &Slice<u8>) -> Result<void, Blake2Error>` | Absorbs public message bytes |
| `Blake2b::update_secret` | `pub fn update_secret(self : &mut Blake2b, msg : &Slice<Secret<u8>>) -> Result<void, Blake2Error>` | Absorbs secret message bytes with no `declassify` |
| `Blake2b::finish` | `pub fn finish(self : &mut Blake2b) -> Result<SecretBytes, Blake2Error>` | Returns the digest and wipes the state. A later `update` or `finish` gives `Finished` |
| `blake2b_hash` | `pub fn blake2b_hash(size : i32, msg : &Slice<u8>) -> Result<Vec<u8>, Blake2Error>` | Unkeyed `size`-byte digest of public `msg` |
| `blake2b_512`, `blake2b_384`, `blake2b_256` | `pub fn blake2b_512(msg : &Slice<u8>) -> Vec<u8>` | Unkeyed 64-, 48-, and 32-byte digests of public `msg` |
| `blake2b_mac` | `pub fn blake2b_mac(size : i32, key : &Slice<Secret<u8>>, msg : &Slice<u8>) -> Result<SecretBytes, Blake2Error>` | Keyed `size`-byte digest |
| `blake2b_add_counter` | `pub fn blake2b_add_counter(t0 : u64, t1 : u64, inc : u64) -> (u64, u64)` | Adds to the 128-bit byte counter (public so that tests reach the carry into the high word) |
| `Blake2Xb::new` | `pub fn new(length : u32, key : &Slice<Secret<u8>>) -> Result<Blake2Xb, Blake2Error>` | XOF state for `length` output bytes, or `BLAKE2X_UNKNOWN_LENGTH`. A length of `0xFFFFFFFF` gives `TooLong`, as in Go |
| `Blake2Xb::update`, `Blake2Xb::update_secret` | `pub fn update(self : &mut Blake2Xb, msg : &Slice<u8>) -> Result<void, Blake2Error>` | Absorb public or secret input before the first `read` |
| `Blake2Xb::read` | `pub fn read(self : &mut Blake2Xb, n : i32) -> Result<SecretBytes, Blake2Error>` | Reads the next `n` output bytes. Reading past the length, or past 2^32 pieces of 64 bytes, gives `TooLong` |

### `vx_crypto::blake2s`

`Blake2s` and `Blake2Xs` have the same methods as `Blake2b` and `Blake2Xb`. `Blake2Error` and
`BLAKE2X_UNKNOWN_LENGTH` come from `vx_crypto::blake2b`.

| Item | Signature | Description |
| --- | --- | --- |
| `BLAKE2S_BLOCK_BYTES` | `pub const BLAKE2S_BLOCK_BYTES : i32 = 64` | Message block length in bytes |
| `BLAKE2S_MAX_BYTES` | `pub const BLAKE2S_MAX_BYTES : i32 = 32` | Largest digest length in bytes |
| `BLAKE2S_MAX_KEY_BYTES` | `pub const BLAKE2S_MAX_KEY_BYTES : i32 = 32` | Largest key length in bytes |
| `BLAKE2S_XOF_MAX_UNKNOWN_BYTES` | `pub const BLAKE2S_XOF_MAX_UNKNOWN_BYTES : u64 = 137438953472` | Largest BLAKE2Xs output in unknown-length mode: 2^32 pieces of 32 bytes (128 GiB) |
| `Blake2s::new` | `pub fn new(size : i32, key : &Slice<Secret<u8>>) -> Result<Blake2s, Blake2Error>` | Streaming state for a `size`-byte digest (1 to 32) and a key of 0 to 32 bytes |
| `blake2s_hash` | `pub fn blake2s_hash(size : i32, msg : &Slice<u8>) -> Result<Vec<u8>, Blake2Error>` | Unkeyed `size`-byte digest of public `msg` |
| `blake2s_256` | `pub fn blake2s_256(msg : &Slice<u8>) -> Vec<u8>` | Unkeyed 32-byte digest of public `msg` |
| `blake2s_mac` | `pub fn blake2s_mac(size : i32, key : &Slice<Secret<u8>>, msg : &Slice<u8>) -> Result<SecretBytes, Blake2Error>` | Keyed `size`-byte digest |
| `blake2s_128_mac` | `pub fn blake2s_128_mac(key : &Slice<Secret<u8>>, msg : &Slice<u8>) -> Result<SecretBytes, Blake2Error>` | 16-byte keyed digest. An empty key gives `KeyRequired`, as Go's `New128` refuses it |
| `blake2s_add_counter` | `pub fn blake2s_add_counter(t0 : u32, t1 : u32, inc : u32) -> (u32, u32)` | Adds to the 64-bit byte counter (public so that tests reach the carry into the high word) |
| `Blake2Xs::new` | `pub fn new(length : u16, key : &Slice<Secret<u8>>) -> Result<Blake2Xs, Blake2Error>` | XOF state for `length` output bytes, or `BLAKE2X_UNKNOWN_LENGTH`. A length of `65535` gives `TooLong`, as in Go |

### `vx_crypto::ed25519`

| Item | Signature | Description |
| --- | --- | --- |
| `ED25519_SEED_BYTES` | `pub const ED25519_SEED_BYTES : i32 = 32` | Private key seed length in bytes |
| `ED25519_PUBLIC_KEY_BYTES` | `pub const ED25519_PUBLIC_KEY_BYTES : i32 = 32` | Public key length in bytes |
| `ED25519_PRIVATE_KEY_BYTES` | `pub const ED25519_PRIVATE_KEY_BYTES : i32 = 64` | Seed followed by the public key, as Go and libsodium store it |
| `ED25519_SIGNATURE_BYTES` | `pub const ED25519_SIGNATURE_BYTES : i32 = 64` | Signature length in bytes |
| `ED25519_MAX_CONTEXT_BYTES` | `pub const ED25519_MAX_CONTEXT_BYTES : i32 = 255` | Longest Ed25519ctx or Ed25519ph context |
| `ED25519PH_HASH_BYTES` | `pub const ED25519PH_HASH_BYTES : i32 = 64` | Length of the SHA-512 hash that Ed25519ph signs |
| `Ed25519Error` | `pub enum Ed25519Error { BadSeedLength, BadPrivateKeyLength, PrivateKeyMismatch, BadPublicKeyLength, BadPublicKey, BadSignatureLength, BadHashLength, BadContextLength, InvalidSignature }` | Errors from key parsing, signing, and verification |
| `Ed25519PrivateKey::from_seed` | `pub fn from_seed(seed : &Slice<Secret<u8>>) -> Result<Ed25519PrivateKey, Ed25519Error>` | Private key from a 32-byte seed, which the caller gets with `&Entropy` |
| `Ed25519PrivateKey::from_bytes` | `pub fn from_bytes(key : &Slice<Secret<u8>>) -> Result<Ed25519PrivateKey, Ed25519Error>` | Private key from 64 bytes. Gives `PrivateKeyMismatch` when the public half does not match the seed |
| `Ed25519PrivateKey::seed`, `to_bytes`, `public_key` | `pub fn public_key(self : &Ed25519PrivateKey) -> Vec<u8>` | The seed and the 64-byte form as `SecretBytes`, and the public key |
| `ed25519_sign` | `pub fn ed25519_sign(key : &Ed25519PrivateKey, msg : &Slice<u8>) -> Vec<u8>` | 64-byte Ed25519 signature of `msg` |
| `ed25519_verify` | `pub fn ed25519_verify(public_key : &Slice<u8>, msg : &Slice<u8>, sig : &Slice<u8>) -> Result<void, Ed25519Error>` | Checks a signature with Go's rules |
| `ed25519ctx_sign`, `ed25519ctx_verify` | `pub fn ed25519ctx_sign(key : &Ed25519PrivateKey, msg : &Slice<u8>, context : &Slice<u8>) -> Result<Vec<u8>, Ed25519Error>` | Ed25519ctx with a context of 0 to 255 bytes |
| `ed25519ph_sign`, `ed25519ph_verify` | `pub fn ed25519ph_sign(key : &Ed25519PrivateKey, hash : &Slice<u8>, context : &Slice<u8>) -> Result<Vec<u8>, Ed25519Error>` | Ed25519ph of a 64-byte SHA-512 hash, with a context of 0 to 255 bytes |

Verification follows Go's `crypto/ed25519`: it checks `[S]B = R + [k]A` without the cofactor,
refuses an `S` of L or more and an `R` that is not in canonical form, and accepts a public key whose
encoding is not canonical. `k` is the hash of the signature and key bytes as given. Two
implementations that differ on these rules accept different signatures, and the edge-case vectors
in the tests pin them.

`edwards25519.vx`, `scalar25519.vx`, and `field25519.vx` are public so that their tests can reach
them, but apps use `ed25519.vx`. `field25519.vx` keeps fiat-crypto's bounds in two types: `Fe`
(tight) and `FeLoose` (loose). `fe_add`, `fe_sub`, and `fe_opp` take `Fe` and give `FeLoose`, and
`fe_carry_mul` and `fe_carry_square` take `FeLoose` and give `Fe`, so a chain of additions that
fiat's proof does not cover does not compile.

### `vx_crypto::bech32`

| Item | Signature | Description |
| --- | --- | --- |
| `BECH32_MAX_LEN` | `pub const BECH32_MAX_LEN : i32 = 90` | BIP-173 maximum length of a Bech32 or Bech32m string, in bytes |
| `Bech32Variant` | `pub enum Bech32Variant { Bech32, Bech32m }` | Checksum variant (BIP-173 or BIP-350) |
| `Bech32Error` | `pub enum Bech32Error { TooLong, TooShort, MixedCase, NoSeparator, EmptyHrp, BadHrpChar(i32), BadChar(i32), BadChecksum, BadWord(i32), BadPadding, Invalid }` | Errors from encoding, decoding, and 5-to-8 bit conversion |
| `Bech32Decoded` | `pub struct Bech32Decoded { pub hrp : String, pub words : Vec<u8>, pub variant : Bech32Variant }` | Decoded lowercase HRP, payload 5-bit words (without checksum), and detected variant |
| `bech32_encode` | `pub fn bech32_encode(variant : Bech32Variant, hrp : &String, words : &Slice<u8>) -> Result<String, Bech32Error>` | Encodes `hrp` and 5-bit `words` in the case of `hrp`, with no length limit |
| `bech32_decode` | `pub fn bech32_decode(text : &String, max_len : i32) -> Result<Bech32Decoded, Bech32Error>` | Decodes Bech32 or Bech32m up to `max_len`, returning lowercase `hrp` and payload words |
| `bech32_bytes_to_words` | `pub fn bech32_bytes_to_words(bytes : &Slice<u8>) -> Vec<u8>` | Converts 8-bit bytes to 5-bit words with zero pad bits |
| `bech32_words_to_bytes` | `pub fn bech32_words_to_bytes(words : &Slice<u8>) -> Result<Vec<u8>, Bech32Error>` | Converts 5-bit words to 8-bit bytes, refusing more than 4 pad bits or any non-zero pad bit |
| `bech32_encode_secret` | `pub fn bech32_encode_secret(variant : Bech32Variant, hrp : &String, data : &Slice<Secret<u8>>) -> Result<SecretBytes, Bech32Error>` | Encodes secret bytes in constant time with no `declassify`, in the case of `hrp` |
| `bech32_decode_secret` | `pub fn bech32_decode_secret(variant : Bech32Variant, hrp : &String, text : &Slice<Secret<u8>>) -> Result<SecretBytes, Bech32Error>` | Decodes a secret string in constant time for expected `variant` and `hrp` (either case), wiping the output buffer on error |

### `vx_crypto::aes`

| Item | Signature | Description |
| --- | --- | --- |
| `AES_BLOCK_BYTES` | `pub const AES_BLOCK_BYTES : i32 = 16` | AES block length in bytes (FIPS 197 section 3.1) |
| `AesError` | `pub enum AesError { BadKeyLength, BadInputLength }` | Errors from key setup, block encryption, and CTR32 keystream generation |
| `Aes::new` | `pub fn new(key : &Slice<Secret<u8>>) -> Result<Aes, AesError>` | Expands a 16-, 24-, or 32-byte key into 4-block bit-plane round keys |
| `Aes::encrypt_blocks` | `pub fn encrypt_blocks(self : &Aes, input : &Slice<Secret<u8>>) -> Result<SecretBytes, AesError>` | Runs the FIPS 197 forward cipher on each 16-byte block of `input` |
| `Aes::ctr32_keystream` | `pub fn ctr32_keystream(self : &Aes, prefix : &Slice<u8>, counter : u32, n_blocks : i32) -> Result<SecretBytes, AesError>` | Produces `n_blocks` blocks of `CIPH_K(prefix \|\| be32(counter + i))` with 32-bit wrap (`inc32`) |

Only the forward cipher is provided. GCM, CTR, CMAC, and SIV need only the forward cipher, so there
is no inverse cipher.

### `vx_crypto::gcm`

| Item | Signature | Description |
| --- | --- | --- |
| `GCM_NONCE_BYTES` | `pub const GCM_NONCE_BYTES : i32 = 12` | AES-GCM nonce length in bytes (96 bits) |
| `GCM_TAG_BYTES` | `pub const GCM_TAG_BYTES : i32 = 16` | AES-GCM authentication tag length in bytes (128 bits) |
| `GcmError` | `pub enum GcmError { BadKeyLength, BadNonceLength, TooLong, Authentication }` | Errors from key setup, `seal`, and `open` |
| `AesGcm::new` | `pub fn new(key : &Slice<Secret<u8>>) -> Result<AesGcm, GcmError>` | Builds an AES-GCM state for a 16-, 24-, or 32-byte key and derives the GHASH subkey `H` |
| `AesGcm::seal` | `pub fn seal(self : &AesGcm, nonce : &Slice<u8>, plaintext : &Slice<u8>, ad : &Slice<u8>) -> Result<Vec<u8>, GcmError>` | Encrypts `plaintext` and authenticates `ad` and the ciphertext, returning ciphertext followed by the 16-byte tag |
| `AesGcm::open` | `pub fn open(self : &AesGcm, nonce : &Slice<u8>, ciphertext : &Slice<u8>, ad : &Slice<u8>) -> Result<Vec<u8>, GcmError>` | Verifies the 16-byte tag in constant time before decrypting and returning plaintext |

GHASH multiplies with integer multiplies on masked bits. This is constant time only where an
integer multiply takes the same time for all inputs: x86-64 cores do, Arm promises it only with
the DIT bit set, and RISC-V only with the Zkt extension.

`AesGcm` accepts only a 12-byte (96-bit) nonce and a 16-byte (128-bit) tag. Nonces of other lengths
return `BadNonceLength` because hashing variable-length nonces through GHASH is rare and has a
weaker security bound. The caller must never reuse a nonce with the same key: nonce reuse reveals
the XOR of plaintexts and lets an attacker recover `H` and forge authentication tags.

## Sealing and opening a message

Give `vxc` the folder of the package with `--package`:

```bash
vxc --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto example.vx
```

<!-- vx-doctest: run -->

```vx
import core::ct;
import core::result;
import core::slice;
import std::ct_bytes;
import std::entropy;
import std::root;
import std::vec;
import vx_crypto::aead;
import vx_crypto::chacha20;

fn main(root : Root) -> i32 {
  let key = SecretBytes::random(&root.entropy, AEAD_KEY_BYTES);
  let nonce = root.entropy.bytes(CHACHA_XNONCE_BYTES);
  let mut msg = Vec<u8>::new();
  msg.push(104u8);
  msg.push(105u8);
  let ad = Vec<u8>::new();

  let ct = xseal(
    &key.slice(0, key.len()),
    &nonce.slice(0, nonce.len()),
    &msg.slice(0, msg.len()),
    &ad.slice(0, ad.len())
  ).unwrap();
  let pt = xopen(
    &key.slice(0, key.len()),
    &nonce.slice(0, nonce.len()),
    &ct.slice(0, ct.len()),
    &ad.slice(0, ad.len())
  ).unwrap();
  println!("ciphertext: {} bytes, plaintext: {} bytes", ct.len(), pt.len());
  return 0;
}
```

It prints:

```text
ciphertext: 18 bytes, plaintext: 2 bytes
```

## Signing a message

<!-- vx-doctest: run -->

```vx
import core::ct;
import core::result;
import core::slice;
import std::ct_bytes;
import std::entropy;
import std::root;
import std::vec;
import vx_crypto::ed25519;

fn main(root : Root) -> i32 {
  let seed = SecretBytes::random(&root.entropy, ED25519_SEED_BYTES);
  let key = Ed25519PrivateKey::from_seed(&seed.slice(0, seed.len())).unwrap();
  let public_key = key.public_key();
  let mut msg = Vec<u8>::new();
  msg.push(104u8);
  msg.push(105u8);

  let sig = ed25519_sign(&key, &msg.slice(0, msg.len()));
  let ok = ed25519_verify(
    &public_key.slice(0, public_key.len()),
    &msg.slice(0, msg.len()),
    &sig.slice(0, sig.len())
  ).is_ok();
  println!("signature: {} bytes, verified: {}", sig.len(), ok);
  return 0;
}
```

It prints:

```text
signature: 64 bytes, verified: true
```

The test command needs both packages:
`--package vx_crypto=packages/vx_crypto --package vx_pqc=packages/vx_pqc`, because `ed25519.vx`
uses SHA-512 from `vx_pqc`.

## Security properties

- **No trusted code.** None of the files in `packages/vx_crypto` use `unsafe`, `mlir!`, or `extern`.
  Every test compiles with `--no-trusted-code vx_crypto`.
- **Constant-time secrets.** Keys, subkeys, ChaCha20 round states, block 0 keystream bytes,
  Poly1305 one-time keys and accumulators, and computed tags stay in `Secret<T>` and `SecretBytes`.
  `vxc` rejects any branch, division, shift amount, or index that depends on a `Secret` value
  (E8101).
- **Audited declassifications.** `vxc --audit` lists every `declassify` call in the package:
  - `chacha20.vx`: two calls (`xor_word_public` and `xor_byte_public`) that declassify the XOR of
    the secret keystream with caller data to return the public cipher output. Neither is used for
    the Poly1305 one-time key, which comes from `ChaCha20::keystream_block` as `SecretBytes`.
  - `poly1305.vx`: zero calls.
  - `aead.vx`: two calls, one in `seal_with_cipher` (used by `seal` and `xseal`) to append the 16
    public tag bytes to the ciphertext, and one in `open_with_cipher` (used by `open` and `xopen`)
    to turn the constant-time tag comparison `Choice` into a `Result`.
  - `hmac.vx`: two calls (`make_key_block` and `padded_key`) to pass key bytes to `vx_pqc::sha2`,
    which takes plain bytes and has no branch or index on its input.
  - `hkdf.vx`: one call (`declassify_for_hmac`) to pass IKM and previous output blocks `T(i - 1)`
    as plain HMAC messages, wiping each temporary buffer right after `Hmac` absorbs it.
  - `pbkdf2.vx`: one call (`copy_plain_bytes`) to pass each `U_j` to `Hmac` as a plain message,
    wiping the buffer after use.
  - `blake2b.vx` and `blake2s.vx`: one call each (`b2b_declassify_public_digest` and
    `b2s_declassify_public_digest`), only in the unkeyed one-shot hashes of public bytes
    (`blake2b_hash`, `blake2b_512` and the others), where no key and no secret input entered the
    state. Keyed digests, `finish` and the XOF `read` return `SecretBytes`.
  - `field25519.vx`: zero calls.
  - `scalar25519.vx`: one call in `scalar_from_canonical_bytes`, for whether the bytes are below L,
    which is the public result of the call.
  - `edwards25519.vx`: one call in `point_from_bytes`, for whether the public bytes are a point.
  - `ed25519.vx`: six calls. `sha512_absorb_secret` gives the seed, the prefix, and R to
    `vx_pqc::sha2`, which takes plain bytes and has no branch and no index on its input, and wipes
    the plain copy at once. The public key and the signature are outputs. `from_bytes` gives out
    only whether the public half matches. Verification declassifies `k`, a hash of public data, and
    whether R matches.
  - `scrypt.vx`: four calls in `load_secret_word` (one per byte of a 32-bit word) to declassify
    block `B` for ROMix. ROMix indexes its lookup table by an address that depends on the data of
    `B`, which is the design of scrypt, and `vxc` rejects an index on a `Secret`. ROMix then passes
    its output `B'` to the final PBKDF2 call as a public salt. `B'` is as sensitive as the
    password, and only the wipes of `blocks` and `new_salt` protect it.
  - `bech32.vx`: one call in `bech32_decode_secret`, on the final validity `Choice` that combines
    the HRP, separator, character-set, case, checksum, and padding checks, to return either
    `Ok(SecretBytes)` or `Err(Bech32Error::Invalid)` after wiping the output buffer.
    `bech32_encode_secret` calls no `declassify`.
  - `aes.vx`: zero calls.
  - `gcm.vx`: three calls: `gcm_xor_keystream` (XOR of secret keystream with caller data, used by
    `seal` and `open`), `AesGcm::seal` (the 16 public tag bytes appended to the ciphertext), and
    `AesGcm::open` (the final `Choice` of the constant-time tag comparison, before decrypting any
    plaintext byte).
- **scrypt addressing and memory limit.** Because scrypt indexes memory by data-dependent
  addresses, a co-located process on the same machine can mount a cache attack against it. The
  password and salt only enter constant-time PBKDF2. `SCRYPT_MAX_MEMORY_BYTES` (1 GiB) bounds both
  the ROMix table (`128 * r * N` bytes) and block `B` (`128 * r * p` bytes). Peak resident memory
  is larger because block `B`, the ROMix table, and two `128 * r` byte work buffers can live
  together. Measured peak RSS (`/usr/bin/time -v`): 2128.1 MiB (2,179,224 KiB) for
  `log_n = 1, r = 1, p = 2^23` (1 GiB block `B`), and 2639.9 MiB (2,703,244 KiB) for
  `log_n = 1, r = 2^22, p = 1` (1 GiB ROMix table plus `x`, `y`, and block `B`).
- **Zeroing on drop.** `SecretBytes`, `ChaCha20`, and `Poly1305` wipe their heap buffers in `Drop`
  with `core::reset` (directly or through `Vec::wipe`), and `Poly1305::finish` wipes its
  accumulator. In `aead.vx`, both the block 0 keystream and the 32-byte Poly1305 one-time key stay
  in `SecretBytes` and are wiped on `Drop`. Four LLVM IR tests
  (`vx_crypto_chacha20_wipes_its_state.vx`, `vx_crypto_poly1305_wipes_its_state.vx`,
  `vx_crypto_aead_wipes_the_poly1305_key.vx`, and `vx_crypto_blake2_wipes_its_state.vx`) check
  that the wipes stay in the emitted IR, including the XChaCha20 subkey in `ChaCha20::new_x`, the
  Poly1305 key and keystream block in `aead.vx`, and the BLAKE2 state, buffer, root digest, and
  XOF output buffer in `blake2b.vx` and `blake2s.vx`.
  Limits of `core::reset`: it wipes only the heap buffers. Copies in stack slots and registers stay,
  and a panic runs no `Drop`. `Hmac::new` wipes the key block after it hashes the two padded keys,
  and the `Drop` of each SHA-2 state in `Hmac` wipes that state. An IR test checks both.
  `HkdfReader` drops its `Hmac` and `SecretBytes`, and `pbkdf2.vx` and `scrypt.vx` wipe their
  temporary plain buffers and ROMix buffers before return. `Blake2b`, `Blake2s`, `Blake2Xb`, and
  `Blake2Xs` wipe their state words and buffers in `finish` and in `Drop`. `Ed25519PrivateKey` wipes
  its seed and prefix and `Scalar` wipes its bytes in `Drop`, and IR tests check these wipes and the
  temporary buffers of signing. The `Drop` of a `Sha512` state of `vx_pqc` wipes the seed, the
  prefix and the nonce digest, and its `compress` wipes its schedule. The `Point` and `Fe` copies on
  the stack are not wiped.
  `Aes::drop` wipes its bit-plane round-key vector and `AesGcm::drop` wipes its hash subkey `H`.
  `Aes::new`, `AesGcm::new`, and `gcm_compute_tag` pre-size every secret vector with
  `Vec::with_capacity` so secret buffers never reallocate without a wipe, and wipe temporary secret
  buffers before returning. An assert in `aes.vx` checks that each secret vector kept its
  capacity. `vx_crypto_aes_gcm_secrets_are_wiped.vx` checks these wipes and allocations in
  unoptimized LLVM IR.
- **Ed25519 constant time.** Signing multiplies the base point with signed 4-bit digits and picks
  each table entry with a `Choice` over all 8 entries. An IR test checks that this path calls no
  `declassify`. Another test counts the `declassify` calls in each Ed25519 module, so a new
  one fails it. Verification uses public data only, and its time depends on the public scalars.

## Sources and licenses

The Vx code in `packages/vx_crypto` is under the Apache License v2.0 with LLVM Exceptions.

| Source | Version or commit | License | Used for |
| --- | --- | --- | --- |
| RFC 8439, *ChaCha20 and Poly1305 for IETF Protocols* | June 2018 | IETF Trust | Specification and test vectors (sections 2.1 to 2.8 and Appendix A) |
| `draft-irtf-cfrg-xchacha-03` | March 2020 | IETF Trust | HChaCha20, XChaCha20, and XChaCha20-Poly1305 specification and test vectors (sections 2.2, 2.3, Appendix A.2.2, and Appendix A.3.1) |
| `C2SP/wycheproof` | `cb2308fa39a7` | Apache-2.0 | Test vectors in `chacha20_poly1305_test.json` (325 cases), `xchacha20_poly1305_test.json` (315 cases), and `ed25519_test.json` (210 cases) |
| RFC 2104, *HMAC: Keyed-Hashing for Message Authentication* | February 1997 | IETF Trust | HMAC specification (section 2) |
| FIPS 198-1, *The Keyed-Hash Message Authentication Code (HMAC)* | July 2008 | Public domain (NIST) | HMAC steps (section 4) |
| RFC 4231, *Identifiers and Test Vectors for HMAC-SHA-224, HMAC-SHA-256, HMAC-SHA-384, and HMAC-SHA-512* | December 2005 | IETF Trust | HMAC-SHA-2 test vectors (sections 4.2 to 4.8) |
| RFC 5869, *HMAC-based Extract-and-Expand Key Derivation Function (HKDF)* | May 2010 | IETF Trust | HKDF specification (sections 2.2 and 2.3) and test vectors (Appendix A.1 to A.3) |
| RFC 8018, *PKCS #5: Password-Based Cryptography Specification Version 2.1* | January 2017 | IETF Trust | PBKDF2 specification (section 5.2) |
| RFC 7914, *The scrypt Password-Based Key Derivation Function* | August 2016 | IETF Trust | scrypt specification (sections 2 to 6) and test vectors (sections 8 to 12) |
| RFC 7693, *The BLAKE2 Cryptographic Hash and Message Authentication Code (MAC)* | November 2015 | IETF Trust | BLAKE2b and BLAKE2s specification (sections 2 and 3) and test vectors (Appendices A, B, and E) |
| BLAKE2X note by Aumasson, Neves, Wilcox-O'Hearn, and Winnerlein | `blake2x.pdf` on blake2.net | Specification only, no text or code copied | BLAKE2Xb and BLAKE2Xs parameter blocks |
| `golang.org/x/crypto` (`blake2b`, `blake2s`) | `9fdfd382df7f` | BSD-3-Clause (Copyright The Go Authors) | Design reference and parity test vectors for `blake2b` and `blake2s` |
| `BLAKE2/BLAKE2` | `ed1974ea8343` | CC0-1.0, OpenSSL, or Apache-2.0 | Test vectors in `blake2b-kat.txt`, `blake2s-kat.txt`, and `blake2-kat.json` |
| RFC 8032, *Edwards-Curve Digital Signature Algorithm (EdDSA)* | January 2017 | IETF Trust | Ed25519, Ed25519ctx, and Ed25519ph (section 5.1), the Python code of section 6 (for test vectors), and test vectors (sections 7.1 to 7.3) |
| H. Hisil, K. K.-H. Wong, G. Carter and E. Dawson, *Twisted Edwards Curves Revisited* | ASIACRYPT 2008 | Formulas only, no code copied | Extended coordinates, addition and doubling in `edwards25519.vx` |
| `mit-plv/fiat-crypto` (`fiat-c/src/curve25519_32.c`) | `88d4884b1206` | MIT, Apache-2.0, or BSD-1-Clause | Field arithmetic of `field25519.vx`, ported function by function |
| `golang/go` (`crypto/internal/fips140/edwards25519`, `crypto/internal/fips140/ed25519`, `crypto/ed25519`) | `d8a24c1c9c55` | BSD-3-Clause (Copyright The Go Authors) | Design of the point and signature code, and parity tests including `testdata/sign.input.gz` |
| A. Menezes, P. van Oorschot and S. Vanstone, *Handbook of Applied Cryptography* | 1996, Algorithm 14.42 | Algorithm only, no code copied | Barrett reduction in `scalar25519.vx` |
| D. J. Bernstein, N. Duif, T. Lange, P. Schwabe and B.-Y. Yang, *High-speed high-security signatures* | 2011, section 4 | Algorithm only, no code copied | Signed radix-16 digits in `scalar25519.vx` |
| D. Hankerson, A. Menezes and S. Vanstone, *Guide to Elliptic Curve Cryptography* | 2004, Algorithm 3.35 | Algorithm only, no code copied | Width-w non-adjacent form in `scalar25519.vx` |
| `filippo.io/mostly-harmless/ed25519vectors` | `30a2d7243a94` | BSD-3-Clause (Copyright 2019 Google LLC) | 768 edge-case vectors of Go's `TestEd25519Vectors` |
| `C2SP/CCTV` (`ed25519/ed25519vectors.json`) | `b88c4b206254` | BSD-3-Clause | 914 edge-case vectors and the list of low-order encodings |
| `draft-irtf-cfrg-ristretto255-decaf448-00` | Appendix A.4 | IETF Trust | `SqrtRatio` test vectors, through Go's `TestSqrtRatio` |
| `C2SP/wycheproof` (KDF suites) | `cb2308fa39a7` | Apache-2.0 | Test vectors in `hmac_sha256_test.json` (174 cases), `hmac_sha512_test.json` (174 cases), `hkdf_sha256_test.json` (86 cases), `hkdf_sha512_test.json` (83 cases), `pbkdf2_hmacsha256_test.json` (60 cases), and `pbkdf2_hmacsha512_test.json` (58 cases) |
| NIST FIPS 197, *Advanced Encryption Standard (AES)* | Updated May 9, 2023 | Public domain (NIST) | AES forward cipher and key expansion (`aes.vx`), Appendix A/B and standard vectors in `aes.txt` |
| J. Boyar and R. Peralta, *A New Combinational Logic Minimization Technique with Applications to Cryptology* | SEA 2010 | Circuit formula only, no code copied | 115-gate bit-plane AES S-box in `aes.vx` |
| NIST SP 800-38D, *Recommendation for Block Cipher Modes of Operation: Galois/Counter Mode (GCM) and GMAC* | November 2007 | Public domain (NIST) | `inc32` and GCTR in `aes.vx`, GF(2^128) multiplication, GHASH, and GCM in `gcm.vx` and `gcm.txt` |
| T. Pornin, BearSSL | GHASH with integer multiplies | Technique only, no code copied | Constant-time 4-mask 32-bit carry-less multiplication in `gcm.vx` |
| `C2SP/wycheproof` (`aes_gcm_test.json`) | `cb2308fa39a7` | Apache-2.0 | Test vectors in `gcm.txt` (all 316 cases: 197 with 96-bit IV, 119 with non-96-bit IV) |

## Tests

The test programs are in [`tests/frontend/pass/packages/`](../../tests/frontend/pass/packages/), and
their vector files and generators are in [`packages/vx_crypto/tests/vectors/`](tests/vectors/).

| Module | Vectors and checks | Test |
| --- | --- | --- |
| `chacha20.vx` | RFC 8439 (2.1.1, 2.2.1, 2.3.2, 2.4.2, A.1, A.2), `draft-irtf-cfrg-xchacha-03` (2.2.1, A.2.2), 66 vectors of this project (50 ChaCha20 and 16 XChaCha20, outputs from OpenSSL), each run in place, at byte offsets 0 to 7, and in pieces, plus the last block before the counter overflows and the `set_counter` rules | `vx_crypto_chacha20.vx` |
| `chacha20.vx` | LLVM IR check that `ChaCha20::drop` wipes `key` and `buf` (for both `new` and `new_x`) and `ChaCha20::new_x` drops its temporary `SecretBytes` subkey | `vx_crypto_chacha20_wipes_its_state.vx` |
| `poly1305.vx` | RFC 8439 (2.5.2, A.3), 63 vectors of this project (tags from OpenSSL), each in one call and in parts, and a chain of 10000 tags | `vx_crypto_poly1305.vx` |
| `poly1305.vx` | LLVM IR check that `Poly1305::drop` wipes `h`, `r`, and `s`, and `Poly1305::finish` wipes `h` | `vx_crypto_poly1305_wipes_its_state.vx` |
| `aead.vx` | RFC 8439 (2.6.2, 2.8.2, A.4, A.5), `draft-irtf-cfrg-xchacha-03` (A.3.1), 72 vectors of this project (48 ChaCha20-Poly1305 and 24 XChaCha20-Poly1305, outputs from OpenSSL) with tamper tests, 512 random round trips, Wycheproof (325 ChaCha20-Poly1305 and 315 XChaCha20-Poly1305 cases), and 3 OpenSSL-verified Poly1305 reduction boundary vectors | `vx_crypto_aead.vx` |
| `aead.vx` | LLVM IR check that `poly1305_key_from_cipher` calls `ChaCha20::keystream_block` and drops the block 0 `SecretBytes` with no `declassify` in its body, `ChaCha20::keystream_block` calls no `declassify`, `xor_key_stream`, `xor_in_place`, `xor_byte_public`, or `xor_word_public` in its body, `seal_with_cipher` and `open_with_cipher` drop the Poly1305 key and tag `SecretBytes` on every exit path, and `seal`, `open`, `xseal`, and `xopen` drop `ChaCha20` | `vx_crypto_aead_wipes_the_poly1305_key.vx` |
| `hmac.vx` | RFC 4231 (4.2 to 4.8: 28 vectors), Wycheproof (174 HMAC-SHA-256 and 174 HMAC-SHA-512 cases), 192 vectors of this project (keys and messages on each side of the block size and of the padding edge), and `ct_equal` on 0 to 65 bytes | `vx_crypto_hmac.vx` |
| `hmac.vx` | LLVM IR check that `Hmac::new` wipes the key block after it hashes the two padded keys, `Hmac::reset` and `Hmac::finish` drop the SHA-2 state that they replace or clone, and the drop of an `Hmac` drops its three SHA-2 states | `vx_crypto_hmac_wipes_its_key_block_and_hash_states.vx` |
| `hkdf.vx` | RFC 5869 (A.1 to A.3: 3 vectors), Wycheproof (86 HKDF-SHA-256 and 83 HKDF-SHA-512 cases), 28 vectors of this project, reads in pieces of many sizes, and the 255-block limit | `vx_crypto_hkdf.vx` |
| `pbkdf2.vx`, `scrypt.vx` | RFC 7914 (sections 8 to 12, including `N = 2^20, r = 8`), Wycheproof (60 PBKDF2-HMAC-SHA-256 and 58 PBKDF2-HMAC-SHA-512 cases), and 119 key and parameter vectors of this project | `vx_crypto_scrypt.vx` |
| `blake2b.vx`, `blake2s.vx` | RFC 7693 (Appendices A, B, and E), every BLAKE2b, BLAKE2s, BLAKE2Xb, and BLAKE2Xs vector of the BLAKE2 reference KAT files (512 of each, keyed and unkeyed), `golang.org/x/crypto` (`hashes`, `hashes128`, `hashes2X`, the unknown-length XOF vectors, and `TestSelfTest`), 132 extra vectors from Python's `hashlib`, and 4 long BLAKE2X vectors past 256 pieces; each message in one call, in pieces, and through `update_secret` | `vx_crypto_blake2.vx` |
| `blake2s.vx` (past 4 GiB) | 2 Python `hashlib.blake2s` vectors at 2^32 bytes (carry in `finish`) and 2^32 + 65 bytes (keyed, carry in `update` and `update_secret`) | `vx_crypto_blake2s_past_4_gib.vx` |
| `blake2b.vx`, `blake2s.vx` | LLVM IR check that `Blake2b::drop`, `Blake2b::finish`, `Blake2s::drop`, and `Blake2s::finish` wipe `h` and `buf`, and `Blake2Xb::drop` and `Blake2Xs::drop` wipe `root` and `out_buf` | `vx_crypto_blake2_wipes_its_state.vx` |
| `field25519.vx` | Go's `field` tests, every operation against Python integers on random and edge values, limbs at fiat-crypto's tight and loose bounds, and `sqrt_ratio` against the ristretto draft and by its properties | `vx_crypto_field25519.vx` |
| `scalar25519.vx` | Go's scalar tests, Go's clamping and NAF vectors, and Python integers near 0, L, 2^252, 2^253, and 2^256 | `vx_crypto_scalar25519.vx` |
| `scalar25519.vx` | LLVM IR check that `Scalar::drop` and the scalar arithmetic wipe their buffers | `vx_crypto_scalar25519_wipes_its_state.vx` |
| `field25519.vx`, `scalar25519.vx` | Each check of a bad input stops the program with its own message | `vx_crypto_curve25519_parts_stop_on_bad_input.vx` |
| `edwards25519.vx` | Go's edwards25519 tests (with the dalek vectors), torsion points, the low-order encodings of C2SP CCTV, and scalars up to 2^255 - 1, against Python | `vx_crypto_edwards25519.vx` |
| `edwards25519.vx` | LLVM IR check that the constant-time multiply calls no `declassify` and wipes its digits | `vx_crypto_edwards25519_stays_constant_time.vx` |
| `ed25519.vx` | RFC 8032 (7.1 to 7.3), Go's `crypto/ed25519` tests and its 128 golden signatures, Wycheproof (210 cases), Go's 768 and C2SP's 914 edge-case vectors, contexts of 128 and 255 bytes, edge cases under ctx and ph, and each exact error | `vx_crypto_ed25519.vx` |
| `ed25519.vx` | LLVM IR check that the private key and signing wipe their secrets | `vx_crypto_ed25519_wipes_its_state.vx` |
| `field25519.vx`, `scalar25519.vx`, `edwards25519.vx`, `ed25519.vx` | The number of `declassify` calls that `vxc --audit` lists in each module: 0, 1, 1, and 6 | `vx_crypto_ed25519_declassify_count.vx` |
| `scrypt.vx` (1 GiB limits) | 2 OpenSSL-generated 1 GiB limit vectors (`log_n = 1, r = 1, p = 2^23` and `log_n = 1, r = 2^22, p = 1`) | `vx_crypto_scrypt_at_its_memory_limit.vx` |
| `aes.vx` | FIPS 197 Appendix B and standard 128-/192-/256-bit vectors, exhaustive 1024-block S-box sweep across all 64 batch positions per key size, 36 random ECB vectors, 216 CTR32 keystream vectors including 32-bit wrap, and error/batch-equivalence checks | `vx_crypto_aes.vx` |
| `aes.vx` | Pins the `declassify` count of `aes.vx` in `vxc --audit` at 0 | `vx_crypto_aes_declassify_count.vx` |
| `gcm.vx` | All 316 Wycheproof `aes_gcm_test.json` cases (197 with 96-bit IV, 119 non-96-bit IV rejected as `BadNonceLength`), 486 generated OpenSSL-checked vectors across all three key sizes up to 65541 bytes, and bit-level tag/ciphertext/AD/nonce tamper checks | `vx_crypto_gcm.vx` |
| `gcm.vx` | Pins the `declassify` count of `gcm.vx` in `vxc --audit` at 3 | `vx_crypto_gcm_declassify_count.vx` |
| `gcm.vx` (length block) | One OpenSSL vector with 2^29 + 7 bytes of associated data, so byte 4 of the bit length is set | `vx_crypto_gcm_with_512_mib_of_associated_data.vx` |
| `aes.vx`, `gcm.vx` | LLVM IR check that `Aes::drop` and `AesGcm::drop` wipe their secret vectors, `Aes::new`, `AesGcm::new`, and `gcm_compute_tag` use `Vec::with_capacity` and never `Vec::new`, `AesGcm::open` checks the tag before calling `gcm_xor_keystream`, and the keystream comes in pieces of at most 4 KiB | `vx_crypto_aes_gcm_secrets_are_wiped.vx` |

Run each vector test from the repository root:

```bash
env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  tests/frontend/pass/packages/vx_crypto_chacha20.vx --run < packages/vx_crypto/tests/vectors/chacha20.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  tests/frontend/pass/packages/vx_crypto_poly1305.vx --run < packages/vx_crypto/tests/vectors/poly1305.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  tests/frontend/pass/packages/vx_crypto_aead.vx --run < packages/vx_crypto/tests/vectors/aead.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  --package vx_pqc=packages/vx_pqc \
  tests/frontend/pass/packages/vx_crypto_aes.vx --run < packages/vx_crypto/tests/vectors/aes.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  --package vx_pqc=packages/vx_pqc \
  tests/frontend/pass/packages/vx_crypto_gcm.vx --run < packages/vx_crypto/tests/vectors/gcm.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  --package vx_pqc=packages/vx_pqc \
  tests/frontend/pass/packages/vx_crypto_hmac.vx --run < packages/vx_crypto/tests/vectors/hmac.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  --package vx_pqc=packages/vx_pqc \
  tests/frontend/pass/packages/vx_crypto_hkdf.vx --run < packages/vx_crypto/tests/vectors/hkdf.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  --package vx_pqc=packages/vx_pqc \
  tests/frontend/pass/packages/vx_crypto_scrypt.vx --run < packages/vx_crypto/tests/vectors/scrypt.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  --package vx_pqc=packages/vx_pqc \
  tests/frontend/pass/packages/vx_crypto_scrypt_at_its_memory_limit.vx --run < packages/vx_crypto/tests/vectors/scrypt_limits.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  --package vx_pqc=packages/vx_pqc \
  tests/frontend/pass/packages/vx_crypto_blake2.vx --run < packages/vx_crypto/tests/vectors/blake2.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  --package vx_pqc=packages/vx_pqc \
  tests/frontend/pass/packages/vx_crypto_blake2s_past_4_gib.vx --run < packages/vx_crypto/tests/vectors/blake2_limits.txt

for name in field25519 scalar25519 edwards25519 ed25519; do
  env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
    --package vx_pqc=packages/vx_pqc \
    tests/frontend/pass/packages/vx_crypto_$name.vx --run < packages/vx_crypto/tests/vectors/$name.txt
done
```

The Ed25519 IR tests, the HMAC IR test and the stop test build their program or its IR once, into
the scratch path `%t`, and then check it once for each prefix. Run their `// RUN:` lines with `%s`
set to the test file and `%t` set to a scratch path, as the test suite does.

Run the four LLVM IR wipe tests from the repository root with `mlir-translate` and `FileCheck`
from the LLVM `bin` folder on `PATH` (for example after `source config.local`):

```bash
vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx --emit-llvm 2>&1 \
  | mlir-translate --mlir-to-llvmir \
  | FileCheck tests/frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx --check-prefix=DROP

vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx --emit-llvm 2>&1 \
  | mlir-translate --mlir-to-llvmir \
  | FileCheck tests/frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx --check-prefix=USE

vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx --emit-llvm 2>&1 \
  | mlir-translate --mlir-to-llvmir \
  | FileCheck tests/frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx --check-prefix=XUSE

vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx --emit-llvm 2>&1 \
  | mlir-translate --mlir-to-llvmir \
  | FileCheck tests/frontend/pass/packages/vx_crypto_chacha20_wipes_its_state.vx --check-prefix=NEWX

vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_poly1305_wipes_its_state.vx --emit-llvm 2>&1 \
  | mlir-translate --mlir-to-llvmir \
  | FileCheck tests/frontend/pass/packages/vx_crypto_poly1305_wipes_its_state.vx --check-prefix=DROP

vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_poly1305_wipes_its_state.vx --emit-llvm 2>&1 \
  | mlir-translate --mlir-to-llvmir \
  | FileCheck tests/frontend/pass/packages/vx_crypto_poly1305_wipes_its_state.vx --check-prefix=FINISH

vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_poly1305_wipes_its_state.vx --emit-llvm 2>&1 \
  | mlir-translate --mlir-to-llvmir \
  | FileCheck tests/frontend/pass/packages/vx_crypto_poly1305_wipes_its_state.vx --check-prefix=ONESHOT

for prefix in SBDROP SBWIPE KEYGEN KSBLOCK SEAL OPEN SEALFN OPENFN XSEALFN XOPENFN; do
  vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_aead_wipes_the_poly1305_key.vx --emit-llvm 2>&1 \
    | mlir-translate --mlir-to-llvmir \
    | FileCheck tests/frontend/pass/packages/vx_crypto_aead_wipes_the_poly1305_key.vx --check-prefix=$prefix
done

for prefix in B2B_DROP B2S_DROP B2B_FINISH B2S_FINISH B2XB_DROP B2XS_DROP B2B_MAC B2S_MAC B2XB_USE B2XS_USE; do
  vxc --package vx_crypto=packages/vx_crypto tests/frontend/pass/packages/vx_crypto_blake2_wipes_its_state.vx --emit-llvm 2>&1 \
    | mlir-translate --mlir-to-llvmir \
    | FileCheck tests/frontend/pass/packages/vx_crypto_blake2_wipes_its_state.vx --check-prefix=$prefix
done
```

To regenerate the vector files from local upstream checkouts without network access:

```bash
python3 -I packages/vx_crypto/tests/vectors/chacha20.py > packages/vx_crypto/tests/vectors/chacha20.txt
python3 -I packages/vx_crypto/tests/vectors/poly1305.py > packages/vx_crypto/tests/vectors/poly1305.txt
python3 -I packages/vx_crypto/tests/vectors/aead.py /path/to/wycheproof > packages/vx_crypto/tests/vectors/aead.txt
python3 -I packages/vx_crypto/tests/vectors/aes.py > packages/vx_crypto/tests/vectors/aes.txt
python3 -I packages/vx_crypto/tests/vectors/gcm.py /path/to/wycheproof > packages/vx_crypto/tests/vectors/gcm.txt
python3 -I packages/vx_crypto/tests/vectors/hmac.py /path/to/rfc4231.txt /path/to/wycheproof > packages/vx_crypto/tests/vectors/hmac.txt
python3 -I packages/vx_crypto/tests/vectors/hkdf.py /path/to/wycheproof > packages/vx_crypto/tests/vectors/hkdf.txt
python3 -I packages/vx_crypto/tests/vectors/scrypt.py /path/to/rfc7914.txt /path/to/wycheproof > packages/vx_crypto/tests/vectors/scrypt.txt
python3 -I packages/vx_crypto/tests/vectors/scrypt.py --limits > packages/vx_crypto/tests/vectors/scrypt_limits.txt
python3 -I packages/vx_crypto/tests/vectors/blake2.py /path/to/blake2-ref /path/to/go-crypto > packages/vx_crypto/tests/vectors/blake2.txt
python3 -I packages/vx_crypto/tests/vectors/blake2.py --limits > packages/vx_crypto/tests/vectors/blake2_limits.txt
python3 -I packages/vx_crypto/tests/vectors/field25519.py > packages/vx_crypto/tests/vectors/field25519.txt
python3 -I packages/vx_crypto/tests/vectors/scalar25519.py > packages/vx_crypto/tests/vectors/scalar25519.txt
python3 -I packages/vx_crypto/tests/vectors/edwards25519.py > packages/vx_crypto/tests/vectors/edwards25519.txt
python3 -I packages/vx_crypto/tests/vectors/edwards25519_tables.py  # prints the basepoint tables of edwards25519.vx
python3 -I packages/vx_crypto/tests/vectors/ed25519.py --upstream /path/to/upstream --check-openssl > packages/vx_crypto/tests/vectors/ed25519.txt
```

`chacha20.py`, `poly1305.py`, `aead.py`, `aes.py`, `gcm.py`, `hmac.py`, `hkdf.py`, and `scrypt.py`
need the Python package `cryptography`, which cross-checks the vectors with OpenSSL.
