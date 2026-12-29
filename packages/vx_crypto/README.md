# vx_crypto

CPU cryptography in Vx. The package gives ChaCha20, XChaCha20, HChaCha20, Poly1305,
ChaCha20-Poly1305, and XChaCha20-Poly1305.

## Modules

| File | What it gives | Standard |
| --- | --- | --- |
| `chacha20.vx` | ChaCha20 and XChaCha20 stream ciphers, the ChaCha20 block function, and HChaCha20 | RFC 8439 sections 2.1 to 2.4, draft-irtf-cfrg-xchacha-03 sections 2.2 and 2.3 |
| `poly1305.vx` | Poly1305 one-time message authentication code, one-shot and streaming | RFC 8439 section 2.5 |
| `aead.vx` | ChaCha20-Poly1305 and XChaCha20-Poly1305 authenticated encryption with associated data | RFC 8439 sections 2.6 and 2.8, draft-irtf-cfrg-xchacha-03 section 2.3 |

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
- **Zeroing on drop.** `SecretBytes`, `ChaCha20`, and `Poly1305` wipe their heap buffers in `Drop`
  with `core::reset` (directly or through `Vec::wipe`), and `Poly1305::finish` wipes its
  accumulator. In `aead.vx`, both the block 0 keystream and the 32-byte Poly1305 one-time key stay
  in `SecretBytes` and are wiped on `Drop`. Three LLVM IR tests
  (`vx_crypto_chacha20_wipes_its_state.vx`, `vx_crypto_poly1305_wipes_its_state.vx`, and
  `vx_crypto_aead_wipes_the_poly1305_key.vx`) check that the wipes stay in the emitted IR,
  including the XChaCha20 subkey in `ChaCha20::new_x` and the Poly1305 key and keystream block in
  `aead.vx`. Limits of `core::reset`: it wipes only the heap buffers. Copies in stack slots and
  registers stay, and a panic runs no `Drop`.

## Sources and licenses

The Vx code in `packages/vx_crypto` is under the Apache License v2.0 with LLVM Exceptions.

| Source | Version or commit | License | Used for |
| --- | --- | --- | --- |
| RFC 8439, *ChaCha20 and Poly1305 for IETF Protocols* | June 2018 | IETF Trust | Specification and test vectors (sections 2.1 to 2.8 and Appendix A) |
| `draft-irtf-cfrg-xchacha-03` | March 2020 | IETF Trust | HChaCha20, XChaCha20, and XChaCha20-Poly1305 specification and test vectors (sections 2.2, 2.3, Appendix A.2.2, and Appendix A.3.1) |
| `golang.org/x/crypto` | `9fdfd382df7f` | BSD-3-Clause (Copyright The Go Authors) | Design reference and parity test vectors for `chacha20`, `internal/poly1305`, and `chacha20poly1305` |
| `C2SP/wycheproof` | `cb2308fa39a7` | Apache-2.0 | Test vectors in `chacha20_poly1305_test.json` (325 cases) and `xchacha20_poly1305_test.json` (315 cases) |

## Tests

The test programs are in [`tests/frontend/pass/packages/`](../../tests/frontend/pass/packages/), and
their vector files and generators are in [`packages/vx_crypto/tests/vectors/`](tests/vectors/).

| Module | Vectors and checks | Test |
| --- | --- | --- |
| `chacha20.vx` | RFC 8439 (2.1.1, 2.2.1, 2.3.2, 2.4.2, A.1, A.2), `draft-irtf-cfrg-xchacha-03` (2.2.1, A.2.2), `golang.org/x/crypto/chacha20` (82 vectors plus overlap, unaligned, step, counter, and overflow tests) | `vx_crypto_chacha20.vx` |
| `chacha20.vx` | LLVM IR check that `ChaCha20::drop` wipes `key` and `buf` (for both `new` and `new_x`) and `ChaCha20::new_x` drops its temporary `SecretBytes` subkey | `vx_crypto_chacha20_wipes_its_state.vx` |
| `poly1305.vx` | RFC 8439 (2.5.2, A.3), `golang.org/x/crypto/internal/poly1305` (68 of 72 vectors, skipping the 4 that set a start state, plus split writes and burn-in) | `vx_crypto_poly1305.vx` |
| `poly1305.vx` | LLVM IR check that `Poly1305::drop` wipes `h`, `r`, and `s`, and `Poly1305::finish` wipes `h` | `vx_crypto_poly1305_wipes_its_state.vx` |
| `aead.vx` | RFC 8439 (2.6.2, 2.8.2, A.4, A.5), `draft-irtf-cfrg-xchacha-03` (A.3.1), `golang.org/x/crypto/chacha20poly1305` (102 vectors, tamper tests, and 512 random round-trips), Wycheproof (325 ChaCha20-Poly1305 and 315 XChaCha20-Poly1305 cases), and 3 OpenSSL-verified Poly1305 reduction boundary vectors | `vx_crypto_aead.vx` |
| `aead.vx` | LLVM IR check that `poly1305_key_from_cipher` calls `ChaCha20::keystream_block` and drops the block 0 `SecretBytes` with no `declassify` in its body, `ChaCha20::keystream_block` calls no `declassify`, `xor_key_stream`, `xor_in_place`, `xor_byte_public`, or `xor_word_public` in its body, `seal_with_cipher` and `open_with_cipher` drop the Poly1305 key and tag `SecretBytes` on every exit path, and `seal`, `open`, `xseal`, and `xopen` drop `ChaCha20` | `vx_crypto_aead_wipes_the_poly1305_key.vx` |

Run each vector test from the repository root:

```bash
env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  tests/frontend/pass/packages/vx_crypto_chacha20.vx --run < packages/vx_crypto/tests/vectors/chacha20.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  tests/frontend/pass/packages/vx_crypto_poly1305.vx --run < packages/vx_crypto/tests/vectors/poly1305.txt

env VX_NO_AST_FALLBACK=1 vxc -O2 --no-trusted-code vx_crypto --package vx_crypto=packages/vx_crypto \
  tests/frontend/pass/packages/vx_crypto_aead.vx --run < packages/vx_crypto/tests/vectors/aead.txt
```

Run the three LLVM IR wipe tests from the repository root with `mlir-translate` and `FileCheck`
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
```

To regenerate the vector files from local upstream checkouts without network access:

```bash
python3 -I packages/vx_crypto/tests/vectors/chacha20.py /path/to/go-crypto > packages/vx_crypto/tests/vectors/chacha20.txt
python3 -I packages/vx_crypto/tests/vectors/poly1305.py /path/to/go-crypto > packages/vx_crypto/tests/vectors/poly1305.txt
python3 -I packages/vx_crypto/tests/vectors/aead.py /path/to/go-crypto /path/to/wycheproof > packages/vx_crypto/tests/vectors/aead.txt
```
