# vx_pqc

Post-quantum cryptography in Vx. The package has the key exchange ML-KEM, the hybrid key exchange
X25519MLKEM768 for TLS 1.3, the signatures SLH-DSA, the signature check of FN-DSA, and the hash
functions that they use. The plan of the package is in
[`docs/discussions/post_quantum_cryptography_and_proofs.md`](../../docs/discussions/post_quantum_cryptography_and_proofs.md),
and its milestones are in [#4700](https://github.com/vx-lang/Vx/issues/4700).

The package is new. Before you use it, read [what holds, and what checks it](#what-holds-and-what-checks-it).

## Schemes

| File | What it gives | Standard | Parameter sets |
| --- | --- | --- | --- |
| `ml_kem.vx` | ML-KEM: key generation, encapsulation and decapsulation | FIPS 203 | ML-KEM-512, ML-KEM-768, ML-KEM-1024 |
| `hybrid.vx` | ML-KEM-768 and X25519 together, for TLS 1.3 | RFC 10024 | X25519MLKEM768 |
| `x25519.vx` | The X25519 key exchange | RFC 7748 | X25519 |
| `slh_dsa.vx` | SLH-DSA signatures: pure SLH-DSA and HashSLH-DSA | FIPS 205 | SLH-DSA-SHAKE-128s, 128f, 192s, 192f, 256s, 256f |
| `fn_dsa_check.vx` | The signature check of FN-DSA, with no signing | Draft FIPS 206 (Falcon, round 3) | FN-DSA-512, FN-DSA-1024 |
| `sha3.vx` | SHA-3 and SHAKE | FIPS 202 | SHA3-224, SHA3-256, SHA3-384, SHA3-512, SHAKE128, SHAKE256 |
| `shake_x4.vx` | SHAKE x4: SHAKE of four messages at once, in `<4 x u64>` vectors | FIPS 202 | SHAKE128, SHAKE256 |
| `sha2.vx` | SHA-2, for HashSLH-DSA | FIPS 180-4 | SHA-224, SHA-256, SHA-384, SHA-512, SHA-512/224, SHA-512/256 |

ML-KEM uses `field.vx` (arithmetic modulo q), `ntt_kem.vx` (its NTT), and `pack.vx` and `poly.vx`
(its byte encodings). `ntt_dsa.vx` and the ML-DSA functions of `field.vx` are for ML-DSA.

Not yet: ML-DSA ([#4712](https://github.com/vx-lang/Vx/issues/4712)), HQC
([#4716](https://github.com/vx-lang/Vx/issues/4716)), and batch signature checks on the GPU
([#4719](https://github.com/vx-lang/Vx/issues/4719)).

## A key exchange with ML-KEM-768

Give vxc the folder of the package with `--package`:

```bash
vxc --package vx_pqc=packages/vx_pqc key_exchange.vx
```

`keygen` and `encaps` take their random bytes from `root.entropy`, which reads the random bytes of
the operating system.

<!-- vx-doctest: run -->

```vx
import core::ct;
import core::option;
import core::slice;
import std::entropy;
import std::root;
import std::vec;
import vx_pqc::ml_kem;

fn main(root : Root) -> i32 {
  let kem = MlKem::ml_kem_768();

  // Alice makes a key pair, and sends the encapsulation key `ek` to Bob.
  let (ek, dk) = kem.keygen(&root.entropy);

  // Bob makes a shared secret and a ciphertext for `ek`, and sends the ciphertext to Alice.
  // `encaps` gives `None` when `ek` fails the check of FIPS 203, section 7.2.
  let (bob_secret, c) = kem.encaps(&root.entropy, &ek.slice(0, ek.len())).unwrap();

  // Alice gets the shared secret from the ciphertext and the decapsulation key `dk`.
  let alice_secret = kem.decaps(&dk.slice(0, dk.len()), &c.slice(0, c.len())).unwrap();

  // A shared secret is `Secret<u8>` bytes: the program cannot print them or branch on them.
  // `ct_eq` compares two of them with no branch, and only the result becomes public.
  let mut same = Choice::from_bool(true);
  for i in 0..alice_secret.len() {
    same = same & alice_secret[i].ct_eq(bob_secret[i]);
  }
  println!("ek: {} bytes, ciphertext: {} bytes", ek.len(), c.len());
  println!("shared secret: {} bytes", alice_secret.len());
  println!("Alice and Bob have the same secret: {}", same.declassify());
  return 0;
}
```

It prints:

```text
ek: 1184 bytes, ciphertext: 1088 bytes
shared secret: 32 bytes
Alice and Bob have the same secret: true
```

`dk` and each shared secret are `SecretBytes`, from `std::ct_bytes`. A `SecretBytes` is not `Copy`,
and it sets its bytes to 0 when the program frees it.

Add `--no-trusted-code vx_pqc` to stop the compile if the package has trusted code, such as an
`unsafe` block (E5003).

## What holds, and what checks it

Section 9 of the plan puts each guarantee in one of five groups, by what checks it. The tables below
give what holds today in each group. "Not yet" marks a guarantee that nothing checks yet.

The tests are in [`tests/frontend/pass/packages/`](../../tests/frontend/pass/packages/), and CI
runs each one. A test that "must fail" is in
[`tests/frontend/fail/formal_verification/`](../../tests/frontend/fail/formal_verification/). It
changes a function of the package, and vxc must refuse the change.

### 1. Proved by vxc, with each proof checked

vxc proves each contract (a `requires`, an `ensures` or a loop invariant) for every input. A
contract that it cannot prove stops the compile. The solver gives a proof with each answer, and vxc
checks that proof with small proof checkers ([how](../../docs/solver/README.md#vxc-checks-every-answer)). With `VX_SOLVER=z3`,
vxc uses z3 and does not check its answers.

| What holds | Code | Checked by |
| --- | --- | --- |
| Barrett reduction gives `a mod q` in \[0, q). The Montgomery reduction of ML-KEM gives `a / 2^16 mod q` in [-(q - 1), q - 1]. | `field.vx` | `vx_pqc_field.vx`. `montgomery_reductions_that_break_their_contracts.vx` must fail. |
| Compress_d and Decompress_d give the value of their formula in FIPS 203, for each d of ML-KEM. The code has no division. | `field.vx` | `vx_pqc_field.vx`. `compress_1_with_the_multiplier_80636.vx` must fail. |
| Power2Round, HighBits, LowBits, MakeHint and UseHint give the value of their definition in FIPS 204. The Montgomery reduction of ML-DSA has a proof of the range of its result only. | `field.vx` | `vx_pqc_field.vx`. `use_hint_that_moves_the_wrong_way.vx` must fail. |
| ByteDecode_d after ByteEncode_d gives back each coefficient, for each d of ML-KEM. The check of an encapsulation key refuses each coefficient from q to 4095. | `pack.vx` | `vx_pqc_pack.vx`. `a_byte_encode_that_mixes_two_coefficients.vx` and `an_encapsulation_key_check_that_lets_q_through.vx` must fail. |
| Each loop over a polynomial gives the encode and decode functions only values in the range that they need. | `poly.vx` | `vx_pqc_poly.vx`. `a_polynomial_loop_that_compresses_before_it_reduces.vx` must fail. |
| No addition or subtraction in the NTT of ML-KEM overflows an i16. None in the NTT of ML-DSA overflows an i32. | `ntt_kem.vx`, `ntt_dsa.vx` | `vx_pqc_ntt_kem.vx`, `vx_pqc_ntt_dsa.vx` |
| Each coefficient that a step of ML-KEM reads is in the range that the step needs. | `ml_kem.vx` | `vx_pqc_ml_kem.vx` |
| The norm check of FN-DSA adds its squares in a u32 with no overflow. | `fn_dsa_check.vx` | `vx_pqc_fn_dsa_check.vx`. `fn_dsa_norm_sums_that_can_wrap.vx` must fail. |
| Not yet: a proof that each index is in bounds. vxc checks each index when the program runs, and an index out of bounds stops the program. `-fno-bounds-checks` removes these checks. | all | Not yet |
| Not yet: a proof for the other integer operations. An operation that no contract covers wraps on overflow, as in all Vx code. | all | Not yet |

### 2. Proved in Lean 4

Not yet ([#4718](https://github.com/vx-lang/Vx/issues/4718)). The plan asks for proofs of three
facts in Lean 4:

- The inverse NTT of an NTT gives back the polynomial.
- A product in the NTT domain is the product modulo X^256 + 1.
- A SIMD or GPU form of the NTT gives the results of the scalar NTT. The package has no such form
  yet.

Today, `vx_pqc_ntt_kem.vx` and `vx_pqc_ntt_dsa.vx` test the first two facts on four pairs of random
polynomials. They compare each NTT with values that Python computed from FIPS 203 and FIPS 204, and
each product with a schoolbook product.

### 3. Checked by vxc in each compile

| What holds | Code | Checked by |
| --- | --- | --- |
| The package has no trusted code: no `unsafe`, no `mlir!` block, no `extern` function and no C code. | all | `--no-trusted-code vx_pqc` (E5003) in `vx_pqc_ml_kem.vx`, `vx_pqc_ml_kem_cctv.vx`, `vx_pqc_ml_kem_with_random_keys.vx`, `vx_pqc_hybrid.vx`, `vx_pqc_x25519.vx`, `vx_pqc_slh_dsa.vx`, `vx_pqc_fn_dsa_check.vx`, `vx_pqc_sha2.vx`, `vx_pqc_shake_x4.vx` and `vx_pqc_ntt_dsa.vx`. Each file of the package is in at least one of them. |
| No branch, division, shift amount or index depends on a `Secret` value (E8101). A program cannot print a `Secret` value or compare it with `==`. | `x25519.vx`, `hybrid.vx`, and `keygen`, `encaps` and `decaps` of `ml_kem.vx`, outside K-PKE | The secret check of vxc, in each compile of `vx_pqc_x25519.vx`, `vx_pqc_hybrid.vx` and the ML-KEM tests. `tests/frontend/fail/a_program_cannot_branch_on_a_secret.vx` must fail. |
| `vxc --audit` lists each place where a `Secret` value becomes public: one `declassify` in `ml_kem.vx` and one in `slh_dsa.vx`, each in `declassify_bytes`, two in `hybrid.vx`, and none in `x25519.vx`. | `ml_kem.vx`, `slh_dsa.vx`, `hybrid.vx`, `x25519.vx` | The audit checks of `vx_pqc_hybrid.vx`, `vx_pqc_x25519.vx` and `vx_pqc_slh_dsa.vx` |
| Not yet: the secret check in K-PKE, the encryption inside ML-KEM. ML-KEM gives the seed d, the message m and the decapsulation key to K-PKE as `u8` bytes, not as `Secret<u8>`. So the secret check of vxc does not cover K-PKE. Valgrind does (group 4). | `ml_kem.vx` | Not yet |
| Not yet: the secret check in SLH-DSA, SHA-3 and SHA-2. The secret key of SLH-DSA is `Secret<u8>` bytes. But SHA-3 and SHA-2 take `u8` bytes, so key generation and signing turn the key into `u8` bytes before they hash it. | `slh_dsa.vx`, `sha3.vx`, `sha2.vx` | Not yet |
| Each secret key and shared secret that the package returns is a `SecretBytes`. A `SecretBytes` is not `Copy`, and a type with a `SecretBytes` field cannot be `Copy` (E3031). | `ml_kem.vx`, `hybrid.vx`, `x25519.vx`, `slh_dsa.vx` | The type check of vxc. `tests/frontend/fail/a_key_that_holds_secret_bytes_cannot_be_copy.vx` must fail. |

### 4. Tested on the machine code

| What holds | Code | Checked by |
| --- | --- | --- |
| No branch and no memory address depends on a secret, in key generation, encapsulation and decapsulation of ML-KEM-512, ML-KEM-768 and ML-KEM-1024. The build is for x86-64-v3 (AVX2), with `-O2`. | `ml_kem.vx` | Valgrind: [`tests/valgrind/run.sh`](tests/valgrind/run.sh), in the `test` job of CI. `branch_on_a_secret.vx` must make Valgrind report a branch on a secret. |
| `ct_eq` and `Choice::select` of `core::ct` compile to code with no branch, for the CPU of the machine that runs the test and for x86-64. | `core::ct` | `tests/optimizations/pass/a_secret_compare_and_select_has_no_branch.vx` |
| `wipe` of `SecretBytes` sets each byte of its buffer to 0, also the bytes past its length. Its `Drop` calls `wipe`, and at `-O3` LLVM keeps that write of zeros before the `free`. | `std::ct_bytes` | `tests/backend/pass/secret_bytes_wipe_sets_each_byte_to_zero.vx` and `tests/optimizations/pass/the_drop_of_secret_bytes_keeps_its_zeroing_write.vx` |
| ML-KEM, X25519 and SLH-DSA wipe each plain copy of a secret before they free it or return. A vector gets `Vec::wipe`, and a tensor gets `wipe` of `core::reset`. The `Drop` of `Keccak` wipes the state of each sponge, and the `Drop` of a number of X25519 wipes its limbs. The `Drop` of `Sha256` and `Sha512` wipes the state and the block of each hash, and their `compress` wipes its schedule `w`. ML-KEM and X25519MLKEM768 take their random seeds with `SecretBytes::random`, which leaves no plain copy. | `ml_kem.vx`, `hybrid.vx`, `x25519.vx`, `slh_dsa.vx`, `sha3.vx`, `sha2.vx` | Five tests check wipes in the LLVM IR: `vx_pqc_ml_kem_decaps_wipes_its_copy_of_the_key.vx`, `vx_pqc_ml_kem_wipes_its_secret_tensors_and_sponge_states.vx`, `vx_pqc_x25519_wipes_the_limbs_of_each_number.vx`, `vx_pqc_slh_dsa_wipes_its_copies_of_the_secret_key.vx` and `vx_pqc_sha2_wipes_its_state_block_and_schedule.vx`. `tests/optimizations/pass/a_wiped_tensor_keeps_its_zeroing_write.vx` checks that LLVM keeps the write of a tensor. |
| Not yet: a wipe of the copies in registers and of some copies on the stack. These are the values of `Copy` types such as the hashes of SLH-DSA, the temporaries of `keccak_f1600` and of `compress` in SHA-2, and the old copy that a move leaves. A panic runs no `Drop`. | all | Not yet |
| Each scheme gives the results of its test vectors. | all | The 10 tests in [Test vectors](#test-vectors) |
| Not yet: Valgrind on X25519, X25519MLKEM768 and SLH-DSA, and on a build for AArch64. | | Not yet |
| Not yet: timing tests with dudect. | | Not yet ([#4713](https://github.com/vx-lang/Vx/issues/4713)) |

### 5. Trusted

Nothing above checks these parts. A bug in one of them can let wrong code pass a check above.

- The proof checkers: `src/hir/smt_check.rs`, `src/hir/lrat.rs` and `src/hir/farkas.rs`.
- The translation of contracts into queries for the solver, in `src/hir/prover.rs`. A wrong
  translation gets a valid proof of the wrong fact.
- The secret check of vxc, and the code of `core::ct`, `std::ct_bytes` and `core::reset`.
- The code generation of vxc: MLIR and LLVM 22. Valgrind checks only the build of ML-KEM for
  x86-64.
- The trusted code of `core` and `std`, such as `unsafe` blocks and `extern` functions.
  `vxc --audit` counts it, and `vxc --audit-library` lists it.
- The Rust compiler that builds vxc.
- The random bytes of the operating system behind `root.entropy`: `getrandom` on Linux and
  `getentropy` on macOS.
- The hardware.

## Test vectors

The files of vectors are in [`packages/vx_pqc/tests/`](tests/). Each script there says where its
vectors come from. A file of NIST ACVP vectors keeps a selection of NIST's vectors, and the `run_all`
script beside it runs every vector of NIST.

| Scheme | Vectors | Test |
| --- | --- | --- |
| ML-KEM | NIST ACVP: key generation, encapsulation, decapsulation and the key checks, for each parameter set | `vx_pqc_ml_kem.vx` |
| ML-KEM | C2SP CCTV: the strcmp and unlucky vectors, the bad keys, and 10,000 accumulated tests for each parameter set | `vx_pqc_ml_kem_cctv.vx` |
| ML-KEM | Key pairs and encapsulations from random bytes, and the key checks of FIPS 203, sections 7.2 and 7.3 | `vx_pqc_ml_kem_with_random_keys.vx` |
| X25519MLKEM768 | 4 vectors that OpenSSL made, because RFC 10024 has none | `vx_pqc_hybrid.vx` |
| X25519 | RFC 7748: 6 vectors and the test of 1000 rounds. Wycheproof: 518 vectors | `vx_pqc_x25519.vx` |
| SLH-DSA | NIST ACVP: key generation, signing and signature checks, for pure SLH-DSA and HashSLH-DSA | `vx_pqc_slh_dsa.vx` |
| FN-DSA | The vectors of round 3 of Falcon: 6 signed messages for each parameter set | `vx_pqc_fn_dsa_check.vx` |
| SHA-3, SHAKE | NIST ACVP, with the Monte Carlo tests | `vx_pqc_sha3.vx` |
| SHAKE x4 | A comparison with the SHAKE of `sha3.vx`, and the examples of FIPS 202 | `vx_pqc_shake_x4.vx` |
| SHA-2 | NIST ACVP, with the Monte Carlo tests | `vx_pqc_sha2.vx` |

Each test gives its command in its `RUN` lines. Run that command from the root of the repository,
after `source config.local`.

## Benchmarks

[`benchmarks/pqc/`](../../benchmarks/pqc/) times `vx_pqc::ml_kem` against libcrux-ml-kem and
mlkem-native. The reports are in [`benchmarks/pqc/results/`](../../benchmarks/pqc/results/):

- [`2026-12-24-m4`](../../benchmarks/pqc/results/2026-12-24-m4/README.md): an Apple M4.
- [`2026-12-24-xeon`](../../benchmarks/pqc/results/2026-12-24-xeon/README.md): an Intel Xeon
  6975P-C.
- [`2026-12-25-m4-slp`](../../benchmarks/pqc/results/2026-12-25-m4-slp/README.md) and
  [`2026-12-25-xeon-slp`](../../benchmarks/pqc/results/2026-12-25-xeon-slp/README.md): Vx with and
  without the SLP vectorizer of LLVM.
- [`2026-12-26-xeon-vector-width`](../../benchmarks/pqc/results/2026-12-26-xeon-vector-width/README.md):
  Vx before and after [#5860](https://github.com/vx-lang/Vx/pull/5860). Since #5860, LLVM uses
  256-bit vectors on a CPU that prefers them.
